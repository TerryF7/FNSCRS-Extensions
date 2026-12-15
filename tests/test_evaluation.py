"""Replay fabricated B–E runs, then hand the lock to a fake inference backend."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from fnscrs_extensions import Turn
from fnscrs_extensions import evaluation as evaluate
from fnscrs_extensions.data import Corpus
from fnscrs_extensions.protocol import (
    CONFIG,
    INPUTS,
    adapter_hashes,
    digest,
    package_hash,
    read,
    write_new,
)
from fnscrs_extensions.scoring import score


class LockChecks(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        work = self.work = Path(temp.name)
        self.movies = set(range(102))
        self.entities = {str(i): i for i in range(105)}
        self.rows = [
            dict(context=["1"], entity=["0"], rec=["0", "11", "11", "104"], dialog_id=3, turn_id=7)
        ]
        cfg = dict(CONFIG["inspired"], train=16, valid=(1, 3), test=(1, 3))
        config = patch.dict(CONFIG, inspired=cfg)
        config.start()
        self.addCleanup(config.stop)
        self.corpus = Corpus(
            self.entities, sorted(self.movies), [], self.rows, [Turn((0,), (11,))] * 25
        )
        self.test_path = work / "toy.jsonl"
        self.test_path.write_text(json.dumps(dict(self.rows[0], dialog_id=11)) + "\n")
        meta = dict(sha256=digest(self.test_path), remaining_targets=3, rows=1)
        test_meta = patch.dict(INPUTS["datasets"]["inspired"]["splits"], test=meta)
        test_meta.start()
        self.addCleanup(test_meta.stop)
        base = dict(
            arm="E",
            dataset="inspired",
            seed=42,
            world=1,
            length=cfg["length"],
            lr=cfg["lr"],
            adam_eps=1e-8,
            code=package_hash(),
            init={},
            examples=253,
            updates=16,
            expected=[64, 32],
            epochs=2,
            probe=True,
        )
        write_new(
            work / "probe/verified.json",
            dict(protocol=base, resume_exact=True, weights_updated=True),
        )
        for arm in "BCDE":
            folder = work / arm
            spec = dict(
                base, arm=arm, epochs=5, examples=16, updates=1, expected=[1, 3], probe=False
            )
            write_new(folder / "protocol.json", spec)
            for ep in range(1, 6):
                ranking = list(range(100))
                if ep in (2, 4) and arm != "E":
                    ranking[1], ranking[11] = ranking[11], ranking[1]
                row = dict(
                    index=0,
                    dialog_id=3,
                    turn_id=7,
                    history=[0],
                    labels=[0, 11, 11, 104],
                    top100=ranking,
                    logits=[1.0] * 100,
                )
                raw = folder / f"valid-{ep:02d}.jsonl.gz"
                with gzip.open(raw, "xt") as stream:
                    stream.write(json.dumps(row) + "\n")
                metrics = score([row], (1, 3))
                if ep == 1 or (ep == 2 and arm != "E"):
                    best = [metrics["hits@10"], metrics["ndcg@10"]]
                    path = folder / f"best-epoch-{ep:02d}"
                    path.mkdir()
                    (path / "adapter_config.json").write_text("{}")
                    # C and D deliberately share one adapter.
                    (path / "adapter_model.safetensors").write_text("C" if arm == "D" else arm)
                receipt = dict(
                    epoch=ep,
                    steps=ep,
                    protocol=spec,
                    metrics=metrics,
                    best=best,
                    best_adapter=path.name,
                    best_hashes=adapter_hashes(path),
                    predictions=raw.name,
                    prediction_sha256=digest(raw),
                )
                write_new(folder / f"epoch-{ep:02d}.json", receipt)
            write_new(folder / "complete.json", receipt)

    def freeze(self):
        return evaluate.freeze(self.work, "inspired", self.corpus)

    def run_test(self):
        return evaluate.test_once(self.work, "inspired", self.corpus, self.work, self.test_path)

    def test_lock_and_drift(self):
        with self.assertRaises(FileNotFoundError):
            self.run_test()
        self.assertFalse((self.work / "evaluation").exists())
        self.freeze()
        lock = evaluate.locked(self.work, "inspired")
        self.assertEqual([r["epoch"] for r in lock["selected"].values()], [2, 2, 2, 1])
        self.assertEqual(lock["F"]["strength"], 0.10)
        with self.assertRaisesRegex(ValueError, "Already frozen"):
            self.freeze()
        (self.work / "E/best-epoch-01/adapter_model.safetensors").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Weight drift"):
            self.run_test()
        self.assertFalse((self.work / "evaluation").exists())

    def test_rejects_missing_stage_or_damaged_raw_file(self):
        (self.work / "C/complete.json").rename(self.work / "C/incomplete")
        with self.assertRaisesRegex(ValueError, "did not finish"):
            self.freeze()
        (self.work / "C/incomplete").rename(self.work / "C/complete.json")
        (self.work / "D/valid-05.jsonl.gz").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "Changed input"):
            self.freeze()
        self.assertFalse((self.work / "LOCK.json").exists())

    def test_excludes_diagnostic_optimizer(self):
        path = self.work / "probe/verified.json"
        probe = read(path)
        probe["protocol"]["adam_eps"] = 1e-4
        path.write_text(json.dumps(probe))
        with self.assertRaisesRegex(ValueError, "Unexpected protocol"):
            self.freeze()
        self.assertFalse((self.work / "LOCK.json").exists())

    def test_bad_lock_and_test_input(self):
        self.freeze()
        with patch("fnscrs_extensions.evaluation.inference") as load:
            self.test_path.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Changed input"):
                self.run_test()
            (self.work / "LOCK.sha256").write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "Broken lock"):
                self.run_test()
            load.assert_not_called()
            self.assertFalse((self.work / "evaluation").exists())

    def test_inference_deduplication_and_reentry(self):
        lock = self.freeze()
        self.assertEqual(lock["validation"]["targets"], 3)
        calls = []

        def emit(adapter, path):
            calls.append(adapter.parent.name)
            ranking = list(range(100))
            if adapter.parent.name != "E":
                ranking[1], ranking[11] = ranking[11], ranking[1]
            row = dict(
                index=0,
                dialog_id=11,
                turn_id=7,
                history=[0],
                labels=[0, 11, 11, 104],
                top100=ranking,
                logits=[1.0] * 100,
            )
            with gzip.open(path, "xt") as stream:
                stream.write(json.dumps(row) + "\n")

        with patch("fnscrs_extensions.evaluation.inference", return_value=emit):
            report = self.run_test()
            self.assertEqual(calls, ["B", "C", "E"])
            self.assertEqual(report["results"]["D"], {"reuse": "C"})
            self.assertEqual(report["results"]["F"]["source"], "E")
            self.assertEqual(report["metrics"]["F"]["hits@50"], report["metrics"]["E"]["hits@50"])
            self.assertEqual(report["paired_contrasts"]["F-E"]["F"], 2)
            with self.assertRaises(FileExistsError):
                self.run_test()
            self.assertEqual(len(calls), 3)

    def test_interrupted_inference_cannot_restart(self):
        self.freeze()

        def stop(*args):
            raise RuntimeError("simulated interruption")

        with patch("fnscrs_extensions.evaluation.inference", return_value=stop):
            with self.assertRaisesRegex(RuntimeError, "simulated interruption"):
                self.run_test()
            with self.assertRaises(FileExistsError):
                self.run_test()
            self.assertFalse((self.work / "evaluation/complete.json").exists())
