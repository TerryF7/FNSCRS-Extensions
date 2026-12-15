"""Recheck the published aggregate arithmetic without any original dialogue data."""

import hashlib
import json
import unittest
from pathlib import Path

from fnscrs_extensions import method
from fnscrs_extensions.paired import BOOTSTRAP_SEED, CONTRASTS, DRAWS
from fnscrs_extensions.protocol import CONFIG, EPOCHS, INPUTS, SEED, STRENGTHS, select_epoch

ROOT = Path(__file__).resolve().parents[1]


class PublishedResults(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.results = json.loads((ROOT / "results" / "seed42.json").read_bytes())

    def test_core_matches_research_module(self):
        digest = hashlib.sha256(Path(method.__file__).read_bytes()).hexdigest()
        self.assertEqual(digest, "7b3dc50c28dd0a8f84ccaaa32579b4d04d9a2582f74ecb30722978024da8078c")

    def test_original_offline_targets(self):
        # Positive context-item pairs after preprocessing, Table 1 of Xu et al.
        targets = {"redial": (3318, 4036), "inspired": (164, 161)}
        self.assertEqual(set(self.results), set(targets))
        for name, (valid, test) in targets.items():
            run = self.results[name]
            self.assertEqual(run["validation"]["targets"], valid)
            self.assertEqual(run["test"]["targets"], test)

    def test_selected_validation_traces(self):
        self.assertEqual(self.results.keys(), CONFIG.keys())
        for name, run in self.results.items():
            self.assertEqual(run["seed"], SEED)
            valid = run["validation"]
            for arm in "BCDE":
                trace = run["selected"][arm]
                self.assertEqual(len(trace["hits"]), EPOCHS)
                entries = [
                    dict(epoch=i, metrics={"hits@10": h, "ndcg@10": n, "count": valid["targets"]})
                    for i, (h, n) in enumerate(zip(trace["hits"], trace["ndcg"], strict=True), 1)
                ]
                chosen = select_epoch(entries)
                self.assertEqual(chosen["epoch"], trace["epoch"], name)
                for key, value in chosen["metrics"].items():
                    self.assertEqual(valid["metrics"][arm][key], value)
            grid = run["grid"]
            self.assertEqual(tuple(row["strength"] for row in grid), STRENGTHS)
            best = max(grid, key=lambda p: (p["hits"], p["ndcg"]))
            self.assertEqual(best["strength"], run["strength"])
            self.assertEqual(best["hits"], valid["metrics"]["F"]["hits@10"])
            self.assertEqual(best["ndcg"], valid["metrics"]["F"]["ndcg@10"])

    def test_target_sets_and_paired_changes(self):
        for name, run in self.results.items():
            self.assertEqual(
                (run["bootstrap_seed"], run["bootstrap_draws"]), (BOOTSTRAP_SEED, DRAWS)
            )
            for phase, split in (("validation", "valid"), ("test", "test")):
                summary = run[phase]
                metadata = INPUTS["datasets"][name]["splits"][split]
                metrics = summary["metrics"]
                self.assertEqual(set(metrics), set("BCDEF" if split == "valid" else "ABCDEF"))
                self.assertEqual(summary["targets"], metadata["remaining_targets"])
                for row in metrics.values():
                    self.assertEqual(row["count"], summary["targets"])
                    self.assertEqual(row["rows"], metadata["rows"])
                    for cutoff in (1, 10, 50):
                        self.assertAlmostEqual(
                            row[f"recall@{cutoff}"], row[f"hits@{cutoff}"] / row["count"], places=12
                        )
                self.assertEqual(metrics["E"]["hits@50"], metrics["F"]["hits@50"])
                if run["strength"] == 0:
                    self.assertEqual(metrics["E"], metrics["F"])
                self.assertEqual(set(summary["paired_contrasts"]), set(CONTRASTS))
                for key, comparison in summary["paired_contrasts"].items():
                    a, b = key.split("-")
                    self.assertEqual(
                        comparison[a] - comparison[b], metrics[a]["hits@10"] - metrics[b]["hits@10"]
                    )
                    for field in ("recall@10", "ndcg@10"):
                        diff = 100 * (metrics[a][field] - metrics[b][field])
                        self.assertAlmostEqual(diff, comparison[field]["difference_pp"], places=9)
                        lower, upper = comparison[field]["ci95_pp"]
                        self.assertLessEqual(lower, upper)
