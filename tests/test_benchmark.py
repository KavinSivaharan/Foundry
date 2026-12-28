"""Synthetic Step 8 tests. No real datasets, Ollama or model weights required."""
import contextlib
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pandas as pd

import benchmark
from benchmark import SEEDS, aggregate, check_protocol, summarize_seed
from finetune import BASE, BUDGET, SETTINGS, STRATEGIES, save_json
from iterate import ROUNDS, draw_subset, read, run
from select_data import agent_selection


class BenchmarkTests(unittest.TestCase):
    def setUp(self):
        self.enterContext(contextlib.chdir(self.enterContext(tempfile.TemporaryDirectory())))

    def test_singleton_redraw_is_reproducible_and_preserves_plan(self):
        train = pd.DataFrame({"x": range(12)})
        labels = pd.Series(["a"] * 10 + ["b"] * 2)
        menu = {"random_sample": {"tool": "random_sample"}}
        calls = [dict(action="random_sample", count=5)]
        args = calls, menu, train, labels, {}, [], 42
        first, seed = draw_subset(*args)
        second, repeated_seed = draw_subset(*args)
        self.assertNotEqual(seed, 42)
        self.assertEqual(seed, repeated_seed)
        pd.testing.assert_frame_equal(first, second)
        self.assertEqual(labels.loc[first.train_index].value_counts().min(), 2)
        self.assertEqual(first.action.value_counts().to_dict(), {"random_sample": 5})
        self.assertEqual(first.train_index.nunique(), 5)

    def test_infeasible_plans_require_a_new_qwen_allocation(self):
        menu = {"filter": dict(tool="feature_filter", label="a"),
                "balance": dict(tool="class_balance", label="a"),
                "other": dict(tool="class_balance", label="b"),
                "random_sample": dict(tool="random_sample")}
        summary = dict(priority_options={"weak": "a", "other": "b"},
                       menu={key: "" for key in menu}, classes={"a": {}, "b": {}})
        bad = dict(priority="weak", rationale="low F1",
                   calls=[dict(action="filter", weight=1, reason="narrow")])
        valid = dict(bad, calls=[dict(action="balance", weight=1, reason="broader"),
                                 dict(action="random_sample", weight=3, reason="coverage")])

        def execute(calls):
            if calls[0]["action"] == "filter":
                raise ValueError("Not enough matching rows")
            return [c["count"] for c in calls]

        with patch("select_data.summarize", return_value=summary), patch("select_data.ask_ollama") as ask:
            ask.side_effect = [bad, bad, bad, valid]
            allocation, plan = agent_selection({}, menu, BUDGET, execute, history={"rounds": []})
        self.assertEqual(ask.call_count, 4)
        self.assertEqual(allocation, [64, 192])
        self.assertEqual(plan["evidence"]["priority_options"], {"weak": "a"})
        self.assertEqual(set(plan["evidence"]["menu"]), {"balance", "random_sample"})
        self.assertEqual(len(plan["rejected_plans"]), 3)

    def test_protocol_pins_all_three_inputs_across_seeds(self):
        folder = Path("work/prepared/demo")
        for part in ("train", "development", "validation"):
            (folder / part).mkdir(parents=True)
            for file in ("X.csv", "y.csv"):
                (folder / part / file).write_text("a\n1\n")
        save_json(folder / "metadata.json", {"seed": 42})
        check_protocol("demo", "cpu")
        check_protocol("demo", "cpu")
        with self.assertRaisesRegex(RuntimeError, "protocol changed"):
            check_protocol("demo", "mps")
        (folder / "validation/y.csv").write_text("a\n2\n")
        with self.assertRaisesRegex(RuntimeError, "protocol changed"):
            check_protocol("demo", "cpu")

    def test_sample_sd_and_per_class_means_require_all_seeds(self):
        trials = []
        for seed, value in zip(SEEDS, [0.4, 0.5, 0.6]):
            scores = dict(macro_f1=value, accuracy=value, gain=value - 0.5, recall={"a": value, "b": 1.0},
                          training_seconds=1, selection_seconds=0.1, peak_rss_mib=10,
                          max_step_mps_driver_mib=None)
            trials.append(dict(seed=seed, strategies={s: scores for s in STRATEGIES}))
        stats = aggregate(trials)["agent_driven"]
        self.assertAlmostEqual(stats["macro_f1"]["mean"], 0.5)
        self.assertAlmostEqual(stats["macro_f1"]["sd"], 0.1)
        self.assertAlmostEqual(stats["gain"]["mean"], 0.0)
        self.assertEqual(stats["recall"]["b"], {"mean": 1.0, "sd": 0.0})
        self.assertNotIn("max_step_mps_driver_mib", stats)
        for bad in (trials[:-1], [trials[0], trials[0], trials[1]]):
            with self.assertRaises(ValueError):
                aggregate(bad)

    def test_resume_mid_round_reuses_completed_stages_and_resets_history_per_seed(self):
        root = benchmark.ROOT
        baseline = root / "demo/baseline"
        calls, measurements = [], []
        pending = [True]

        def choose(key, strategy, source, folder, seed, history):
            number = int(folder.parent.name.split("_")[-1])
            model_seed = int(folder.parents[1].name.split("_")[-1])
            self.assertEqual(seed, model_seed + number - 1)
            self.assertEqual(len(history), number)
            self.assertEqual(source, baseline if number == 1 else folder.parents[1] / f"round_{number-1}" / strategy)
            self.assertNotIn(folder, calls)
            calls.append(folder)
            folder.mkdir(parents=True)
            evidence = dict(priority_options={"low": "a"}, development_history={"rounds": [{"macro_f1": 0.5}]})
            decision = dict(calls=[dict(action="random_sample", count=BUDGET)], seed=seed,
                            priority="low", rationale="a", evidence=evidence, counts={"a": BUDGET}, seconds=1)
            save_json(folder / "decisions.json", decision)
            return decision["calls"]

        def measure(key, device, folder, stage, initial, seed):
            folder.mkdir(parents=True, exist_ok=True)
            number = 0 if folder == baseline else int(folder.parent.name.split("_")[-1])
            if stage == "development" and number == 2 and pending:
                pending.pop()
                raise InterruptedError()
            self.assertNotIn((folder, stage), measurements)
            measurements.append((folder, stage))
            if stage == "training":
                parent = baseline if number == 1 else folder.parents[1] / f"round_{number-1}" / folder.name
                self.assertEqual(initial, BASE if number == 1 else parent / "tabpfn-v2.ckpt")
                result = dict(settings=dict(SETTINGS, random_state=seed), steps=10, rows=BUDGET,
                              curated_indices=list(range(BUDGET)), seconds=2, weights_sha256=str(folder),
                              initial_weights_sha256=str(parent), peak_rss_mib=15, max_step_mps_driver_mib=None)
            else:
                if stage == "development":
                    save_json(folder / "failure_report.json", {})
                result = dict(context_sha256="fixed", weights_sha256=str(folder), accuracy=0.8,
                              macro_f1=0.7 if number == 3 else 0.5, per_class={"a": {"recall": 0.6}},
                              **{stage + "_sha256": stage})
            save_json(folder / f"{stage}.json", result)
            return result

        context = self.enterContext(patch("iterate.multiprocessing.get_context"))
        context.return_value.Pool.return_value.__enter__.return_value.apply.side_effect = lambda fn, args: fn(*args)
        with patch("iterate.choose", choose), patch("iterate.measure", measure), contextlib.redirect_stdout(None):
            with self.assertRaises(InterruptedError):
                run("demo", "cpu", seed=123, benchmark_root=root)
            self.assertFalse((root / "demo/seed_123/comparison.json").exists())
            for seed in (123, 456):
                run("demo", "cpu", seed=seed, benchmark_root=root, order=STRATEGIES[1:] + STRATEGIES[:1])
                result = summarize_seed("demo", seed, read(baseline / "validation.json"))
                self.assertEqual(len(result["agent_history"]), ROUNDS)
                for entry in result["strategies"].values():
                    self.assertEqual(entry["best_round"], 3)
                    self.assertEqual(entry["training_seconds"], 10)
                    self.assertEqual(entry["selection_seconds"], 5)
        self.assertEqual(len(calls), 30)
        self.assertEqual(len(measurements), 2 + 30 * 3)
