"""Offline mathematical regressions for the negative weights and ranker."""

import math
import unittest

import torch

from examples.movie_night import RANKING, scenarios
from fnscrs_extensions import Collaborative, Turn, log_weights, training_turns, weighted_loss
from fnscrs_extensions.protocol import select_epoch
from fnscrs_extensions.scoring import score


class MethodChecks(unittest.TestCase):
    def test_unique_join_and_real_duplicates(self):
        def row(c, targets):
            return dict(context=[c], entity=["0"], rec=list(targets))

        real = [row("a", "0112"), row("b", "3"), row("c", "4"), row("c", "5"), row("d", "4")]
        aug = [row("b", "13"), row("a", "01236345"), row("b", "4"), row("c", "1")]
        turns = list(training_turns(real, aug, {str(i): i for i in range(7)}, set(range(6))))
        self.assertEqual(turns[0], Turn((0,), (1, 1, 2), (3, 4, 5), "matched"))
        self.assertEqual([t.pairing for t in turns[1:]], ["ambiguous"] * 3 + ["missing"])
        self.assertFalse(any(t.extra for t in turns[1:]))

    def test_weights_and_gradient(self):
        turn = Turn((), (1, 2, 2), (3, 4, 5))
        logits = torch.zeros(1, 7, requires_grad=True)
        for arm, mass in [
            ("B", [1] * 7),
            ("C", [1, 1, 0, 1, 1, 1, 1]),
            ("D", [1, 1, 0, 0.5, 0.5, 0.5, 1]),
            ("E", [1, 1, 0, 0.25, 0.5, 0.75, 1]),
        ]:
            loss = weighted_loss(logits, torch.tensor([1]), [log_weights(turn, 1, arm)])
            self.assertAlmostEqual(loss.item(), math.log(sum(mass)), places=6)
            (grad,) = torch.autograd.grad(loss, logits)
            expected = torch.tensor(mass) / sum(mass)
            expected[1] -= 1
            torch.testing.assert_close(grad[0], expected)

    def test_filter_and_rerank(self):
        cf = Collaborative([Turn((0,), (11,))] * 25, set(range(101)))
        row = dict(
            index=0,
            history=[0],
            labels=[0, 11, 11, 50, 51, 102, -100],
            top100=list(range(100)),
            logits=[1.0] * 100,
        )
        orig = score([row], (1, 5))
        new = score([row], (1, 5), cf, 0.25)
        self.assertEqual((orig["hits@10"], orig["hits@50"]), (0, 3))
        self.assertEqual((new["hits@1"], new["hits@50"]), (2, 3))
        self.assertEqual(cf.rerank([1, 11], [0, 0], [], 0.5), [1, 11])
        with self.assertRaises(ValueError):
            score([], (1, 5))

    def test_movie_night(self):
        supported, unseen, sharp = scenarios()
        self.assertEqual(supported[1], unseen[1])
        self.assertEqual(supported[0], sharp[0])
        self.assertEqual(supported[2], [3, 2, 4])
        self.assertEqual(unseen[3], 0)
        self.assertEqual(unseen[2], RANKING)
        self.assertEqual(sharp[2], RANKING)

    def test_selection(self):
        reports = [
            dict(epoch=i + 1, metrics={"hits@10": h, "ndcg@10": n, "count": 20})
            for i, (h, n) in enumerate([(2, 0.1), (3, 0.1), (3, 0.11), (2, 0.2), (3, 0.11)])
        ]
        self.assertEqual(select_epoch(reports)["epoch"], 3)
        with self.assertRaises(ValueError):
            select_epoch(reports[1:])
