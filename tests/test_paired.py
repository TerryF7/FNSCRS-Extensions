"""Regression checks for unequal dialogue sizes and shared resampling."""

import unittest

from fnscrs_extensions.paired import paired
from fnscrs_extensions.scoring import score


class PairedTests(unittest.TestCase):
    def setUp(self):
        self.records = {}
        self.metrics = {}
        for arm in "BCDE":
            rows = []
            for index, labels in enumerate(([0, 0], [0], [1])):
                order = list(range(100))
                if arm == "B":
                    order[0], order[11] = order[11], order[0]
                else:
                    order[1], order[11] = order[11], order[1]
                rows.append(
                    dict(
                        index=index,
                        dialog_id=index // 2,
                        turn_id=index,
                        labels=labels,
                        history=[],
                        top100=order,
                        logits=[1.0] * 100,
                    )
                )
            self.records[arm] = rows
            self.metrics[arm] = score(rows, (3, 4))
        self.metrics["F"] = self.metrics["E"]

    def test_resample_dialogues_then_weight_by_targets(self):
        report = paired(self.records, None, 0, self.metrics)
        self.assertEqual((report["dialogues"], report["turns"], report["targets"]), (2, 3, 4))
        contrast = report["paired_contrasts"]["E-B"]
        self.assertEqual((contrast["B"], contrast["E"]), (1, 3))
        self.assertEqual(contrast["recall@10"]["difference_pp"], 50.0)
        self.assertEqual(contrast["recall@10"]["ci95_pp"], [-100.0, 100.0])
        ci = report["paired_contrasts"]["F-E"]["ndcg@10"]["ci95_pp"]
        self.assertEqual(ci, [0.0, 0.0])

    def test_reject_different_target_occurrences(self):
        self.records["C"][0]["labels"] = [0]
        with self.assertRaisesRegex(ValueError, "Paired samples"):
            paired(self.records, None, 0, self.metrics)
