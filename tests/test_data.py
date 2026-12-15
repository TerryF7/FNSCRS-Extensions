"""Only fabricated training and validation inputs are required."""

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fnscrs_extensions.cli import parser
from fnscrs_extensions.data import Corpus, describe, later_training_overlap, load_corpus
from fnscrs_extensions.method import Turn
from fnscrs_extensions.protocol import CONFIG, INPUTS, digest


class InputTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        tables = {
            "entity2id.json": {str(i): i for i in range(105)},
            "item_ids.json": list(range(100)),
        }
        mapping = {}
        for filename, value in tables.items():
            path = self.root / filename
            path.write_text(json.dumps(value))
            mapping[filename] = digest(path)
        train = dict(
            context=["test row"], entity=["0"], rec=["0", "1", "1", "103"], dialog_id=1, turn_id=1
        )
        splits = {"test": {"file": "heldout.jsonl"}}
        rows = {
            "train": (train, 3),
            "aug": (dict(train, rec=["3", "1", "4", "104"]), 4),
            "valid": (dict(train, dialog_id=2), 3),
        }
        for split, (row, count) in rows.items():
            file = self.root / (split + ".jsonl")
            file.write_text(json.dumps(row) + "\n")
            splits[split] = dict(
                file=file.name, sha256=digest(file), rows=1, remaining_targets=count
            )
        self.enterContext(patch.dict(INPUTS["datasets"], toy=dict(mapping=mapping, splits=splits)))
        self.enterContext(patch.dict(CONFIG, toy=dict(train=3)))

    def test_audit_keeps_real_nonmovies_and_duplicate_labels(self):
        corpus = load_corpus("toy", self.root)
        self.assertEqual(corpus.turns[0].gold, (1, 1, 103))
        self.assertEqual(corpus.turns[0].extra, (3, 4))
        self.assertEqual(describe(corpus)["position_sensitive_labels"], 3)

    def test_data_must_be_isolated_and_hash_checked(self):
        (self.root / "heldout.jsonl").touch()
        with self.assertRaisesRegex(ValueError, "Move the test"):
            load_corpus("toy", self.root)
        (self.root / "heldout.jsonl").unlink()
        (self.root / "train.jsonl").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed input"):
            load_corpus("toy", self.root)

    def test_later_overlap_stays_within_training_dialogues(self):
        rows = [dict(dialog_id=i, turn_id=t) for i, t in [(1, 2), (1, 1), (2, 2)]]
        turns = [Turn((), (3, 3, 8, 15)), Turn((), (15,), tuple(range(10))), Turn((), (1,))]
        corpus = Corpus({}, list(range(20)), rows, [], turns)
        self.assertEqual(later_training_overlap(corpus), dict(turns=1, first_5=1, last_5=1))

    def test_command_line_segment_bounds(self):
        args = parser().parse_args(
            [
                "train",
                "redial",
                "--data",
                "data",
                "--model",
                "model",
                "--adapter",
                "init",
                "--arm",
                "E",
                "--work",
                "run",
                "--probe",
                "split",
                "--from-epoch",
                "1",
                "--until-epoch",
                "2",
            ]
        )
        self.assertEqual((args.start, args.stop), (1, 2))
        self.assertFalse(hasattr(args, "test_file"))
