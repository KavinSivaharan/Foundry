"""Integration checks for the seven registry datasets, using the shared download cache."""
import json
import tempfile
import unittest
from collections import Counter
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

import pandas as pd
import yaml

from inspect_datasets import REGISTRY, counts, fetch, read_tables
from prepare_datasets import save_dataset, stratify


class PreparationTest(unittest.TestCase):
    def test_repeatable_with_conflicting_labels(self):
        x = pd.DataFrame({"feature": [0, 0] + list(range(1, 39))})
        y = pd.Series([0, 1] * 20)
        weights = {"train": 60, "development": 15, "validation": 15, "test": 10}
        splits = stratify(x, y, weights)
        self.assertEqual(splits, stratify(x, y, weights))
        self.assertTrue(any(0 in rows and 1 in rows for rows in splits.values()))

    def test_registry(self):
        datasets = yaml.safe_load(REGISTRY.read_text(encoding="utf-8"))["datasets"]
        with tempfile.TemporaryDirectory() as tmp:
            for key, spec in datasets.items():
                with self.subTest(dataset=key):
                    source = spec["source"]
                    tables = read_tables(source, fetch(source, Path("work/cache"), offline=False))
                    with redirect_stdout(StringIO()):
                        save_dataset(key, spec, tables, Path(tmp))
                    self.check_saved(Path(tmp) / key, tables, spec)

    def check_saved(self, folder, tables, spec):
        meta = json.loads((folder / "metadata.json").read_text(encoding="utf-8"))
        self.assertEqual(meta["seed"], 42)
        target = spec["target"]
        source = pd.concat(tables.values(), ignore_index=True).drop(columns=spec["exclude"])
        features = list(source.drop(columns=target))
        self.assertEqual(meta["categorical"], [c for c in features if c in spec["categorical"]])
        self.assertEqual(meta["numerical"], [c for c in features if c not in spec["categorical"]])

        # Compare the full multiset including each label, preserving repeats and conflicts.
        expected = Counter(source[features + [target]].itertuples(index=False, name=None))
        actual = Counter()
        seen = set()
        pool = tables.get("train", source)
        share = pool[target].value_counts(normalize=True)
        weights = {"train": 60, "development": 15, "validation": 15, "test": 10}
        for name, weight in weights.items():
            x = pd.read_csv(folder / name / "X.csv", float_precision="round_trip")
            y = pd.read_csv(folder / name / "y.csv")[target]
            self.assertEqual(list(x), features)
            self.assertEqual(len(x), len(y))
            self.assertEqual(meta["splits"][name], {"rows": len(x), "label_counts": counts(y)})
            self.assertEqual(set(y), set(share.index))
            profiles = set(x.itertuples(index=False, name=None))
            self.assertTrue(profiles.isdisjoint(seen))
            seen.update(profiles)
            rows = pd.concat([x, y], axis=1)
            actual.update(rows.itertuples(index=False, name=None))
            if name == "test" and "test" in tables:
                pd.testing.assert_frame_equal(rows, tables["test"][features + [target]])
            else:
                total = 90 if "test" in tables else 100
                self.assertLess(abs(len(y) - len(pool) * weight / total), 1)
                self.assertLess((y.value_counts(normalize=True) - share).abs().max(), 0.002)
        self.assertTrue(actual == expected, "Saved feature/label pairs differ from the source")


if __name__ == "__main__":
    unittest.main()
