"""Offline controls for five-round feedback, checkpoint continuity and ranking."""
import contextlib
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

from finetune import BASE, BUDGET, SETTINGS, STRATEGIES, check_training, save_json, validate
from iterate import ROUNDS, best_checkpoints, check_evaluation, choose, feedback, run
from select_data import model_options


def metrics(weights, score):
    return dict(weights_sha256=weights, context_sha256="context", macro_f1=score,
                per_class={"a": {"f1": score - 0.1}, "b": {"f1": score + 0.1}})


class IterationTests(unittest.TestCase):
    def test_history_exposes_only_development_and_allocations(self):
        calls = [dict(action="class_balance(a)", count=128, reason="private")]
        before = metrics("base", 0.5)
        now = metrics("current", 0.45)
        now["validation"] = "private"
        history = feedback([([], before), (calls, now)])
        self.assertNotIn("private", json.dumps(history))
        self.assertEqual(history["rounds"][1]["allocation"], {"class_balance(a)": 128})
        self.assertEqual(history["persistent_below_macro"], ["a"])
        self.assertEqual(history["class_f1_drops"], {"a": -0.05, "b": -0.05})
        self.assertEqual(history["macro_f1_change"], -0.05)

    def test_agent_uses_prior_feedback_and_saves_training_rows(self):
        folder = Path(self.enterContext(tempfile.TemporaryDirectory()))
        train = pd.DataFrame({"feature": range(600)})
        labels = pd.Series(["a", "b"] * 300, name="label")
        report = dict(incorrect=3, macro_f1=0.6, underperforming_classes=["a"], confusions=[],
                      classes={c: dict(incorrect=n, support=5, f1=f, recall=f, small_comparison=True,
                                       high_confidence_errors=0)
                               for c, n, f in [("a", 2, 0.4), ("b", 1, 0.8)]})
        history = [([], metrics("base", 0.7)),
                   ([dict(action="random_sample", count=256)], metrics("current", 0.6))]
        proposal = dict(priority="a missed 2 of 5", rationale="Recover lost F1", calls=[
            dict(action="class_balance(a)", weight=1, reason="More examples of a"),
            dict(action="random_sample", weight=3, reason="Keep class coverage")])
        with patch("iterate.load_inputs", return_value=(train, labels, {}, [], report)), \
                patch("select_data.requests.Session.post") as post:
            post.return_value.json.return_value = dict(done=True, message=dict(content=json.dumps(proposal)))
            calls = choose("demo", "agent_driven", folder, folder, 43, history)
        payload = post.call_args.kwargs["json"]
        self.assertIn("macro_f1_change", payload["messages"][1]["content"])
        self.assertNotIn("validation", json.dumps(payload))
        self.assertEqual(payload["keep_alive"], 0)
        self.assertFalse(payload["think"])
        self.assertEqual([c["count"] for c in calls], [64, 192])
        indices = pd.read_csv(folder / "provenance.csv")["train_index"]
        self.assertEqual(indices.nunique(), BUDGET)
        self.assertEqual(pd.read_csv(folder / "X.csv")["feature"].tolist(), indices.tolist())

    def test_long_class_histories_have_room_without_changing_step_five(self):
        summary = {"classes": {str(i): {} for i in range(10)}}
        self.assertEqual(model_options(summary)["num_ctx"], 3072)
        self.assertEqual(model_options(dict(summary, development_history={}))["num_ctx"], 6144)
        self.assertEqual(model_options({"classes": {"a": {}, "b": {}}, "development_history": {}})["num_ctx"],
                         3072)

    def test_wrong_parent_or_context_is_rejected(self):
        prior = {s: metrics(s, 0.4) for s in STRATEGIES}
        results = {s: dict(initial_weights_sha256=s, weights_sha256=s + "2", settings=SETTINGS,
                           steps=10, rows=BUDGET, curated_indices=list(range(BUDGET)))
                   for s in STRATEGIES}
        check_training(results, prior)
        for bad in ("base", "random"):
            results["agent_driven"]["initial_weights_sha256"] = bad
            with self.assertRaisesRegex(RuntimeError, "starting checkpoint"):
                check_training(results, prior)
        scores = dict(prior["random"], development_sha256="dev")
        for key in ("weights_sha256", "context_sha256", "development_sha256"):
            with self.assertRaises(RuntimeError):
                check_evaluation({**scores, key: "changed"}, scores, "random", "development")
        with self.assertRaisesRegex(ValueError, "Unsupported"):
            validate(None, None, None, None, None, None, None, split="test")

    def test_ranking_uses_validation_and_earliest_tie(self):
        rows = [dict(round=i, strategy=s, development=i / 10, validation=v)
                for s in STRATEGIES for i, v in [(1, 0.4), (2, 0.5), (3, 0.5), (4, 0.3)]]
        self.assertTrue(all(r["round"] == 2 for r in best_checkpoints(rows).values()))

    def test_full_schedule_defers_validation_until_all_decisions(self):
        self.enterContext(contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory())))
        root = Path("work/iterative/demo")
        selections, fits, validations = [], [], []
        history_lengths = []

        def choose(key, strategy, source, folder, seed, history):
            self.assertFalse(validations)
            number = len(selections) // 3 + 1
            prior = root / "baseline" if number == 1 else root / f"round_{number - 1}" / strategy
            self.assertEqual(source, prior)
            self.assertEqual(seed, 41 + number)
            if strategy == "agent_driven":
                history_lengths.append(len(history))
                self.assertEqual(history[-1][1]["weights_sha256"], str(prior))
            selections.append(folder)
            folder.mkdir(parents=True)
            return [{"action": "random_sample", "count": BUDGET}]

        def measure(key, device, folder, stage, initial=BASE, seed=42):
            if stage == "training":
                self.assertFalse(validations)
                number = len(fits) // 3 + 1
                prior = root / f"round_{number - 1}" / folder.name
                self.assertEqual(initial, BASE if number == 1 else prior / "tabpfn-v2.ckpt")
                parent = root / "baseline" if number == 1 else prior
                log = dict(initial_weights_sha256=str(parent), weights_sha256=str(folder),
                           settings=SETTINGS, steps=10, seconds=1, rows=BUDGET,
                           curated_indices=list(range(BUDGET)))
                fits.append(folder)
                save_json(folder / "training.json", log)
                return log
            if stage == "validation":
                self.assertEqual(len(selections), 15)
                self.assertEqual(fits, selections)
                validations.append(folder)
            else:
                self.assertEqual(stage, "development")
                self.assertFalse(validations)
            return {**metrics(str(folder), 0.5), f"{stage}_sha256": stage}

        context = self.enterContext(patch("iterate.multiprocessing.get_context"))
        pool = context.return_value.Pool.return_value.__enter__.return_value
        pool.apply.side_effect = lambda fn, args: fn(*args)
        with patch("iterate.choose", choose), patch("iterate.measure", measure), contextlib.redirect_stdout(None):
            run("demo", "cpu")
        self.assertEqual(history_lengths, list(range(1, ROUNDS + 1)))
        self.assertEqual(validations, [root / "baseline", *fits])
        self.assertEqual(len(set(validations)), 16)
        self.assertNotIn("validation", (root / "development_history.json").read_text())
        self.assertEqual(len(json.loads((root / "comparison.json").read_text())["rows"]), 15)
