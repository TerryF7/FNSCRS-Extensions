"""Exercise all five public CLI stages on a local, synthetic Qwen experiment."""

import hashlib
import io
import json
import tempfile
import unittest
from contextlib import redirect_stdout
from importlib.util import find_spec
from pathlib import Path
from unittest.mock import patch

import torch

if not all(find_spec(name) for name in ("peft", "accelerate", "transformers")):
    raise unittest.SkipTest("Install requirements.txt dependencies to run a miniature experiment")

from peft import PeftModel

from examples.tiny_qwen import ToyTokenizer, tiny_base, tiny_qwen, toy_rows
from fnscrs_extensions.cli import main
from fnscrs_extensions.protocol import CONFIG, INPUTS, digest, read
from fnscrs_extensions.scoring import evaluation_loader, predict
from fnscrs_extensions.training import train_segment


def cpu_inference(model_path, corpus, rows, length):
    tokenizer = ToyTokenizer()
    batches = evaluation_loader(rows, corpus.entities, tokenizer, length)

    def run(adapter, raw):
        model = PeftModel.from_pretrained(
            tiny_base(), str(adapter), local_files_only=True, autocast_adapter_dtype=False
        )
        predict(model, batches, tokenizer, rows, torch.tensor(corpus.items), raw)

    return run


class MiniatureExperiment(unittest.TestCase):
    def test_train_lock_then_test(self):
        root = Path(self.enterContext(tempfile.TemporaryDirectory()))
        data, work, init = root / "data", root / "work", root / "initial"
        data.mkdir()
        tiny_qwen().save_pretrained(init)
        tables = {
            "entity2id.json": {str(i): i for i in range(105)},
            "item_ids.json": list(range(102)),
        }
        mapping = {}
        for file, obj in tables.items():
            (data / file).write_text(json.dumps(obj))
            mapping[file] = digest(data / file)
        real = toy_rows(0, 6)
        splits = {}
        for split, rows in {
            "train": real,
            "aug": [dict(r, rec=["1", "4", "7"]) for r in real],
            "valid": toy_rows(6, 9),
            "test": toy_rows(9, 11),
        }.items():
            payload = "".join(json.dumps(row) + "\n" for row in rows).encode()
            file = split + ".jsonl"
            splits[split] = dict(
                file=file,
                sha256=hashlib.sha256(payload).hexdigest(),
                rows=len(rows),
                remaining_targets=sum(len(r["rec"]) for r in rows),
            )
            if split == "test":
                heldout = payload
            else:
                (data / file).write_bytes(payload)
        cfg = dict(train=12, valid=(3, 6), test=(2, 4), lr=0.0001, length=16)
        self.enterContext(patch.dict(CONFIG, toy=cfg))
        self.enterContext(patch.dict(INPUTS["datasets"], toy=dict(mapping=mapping, splits=splits)))
        self.enterContext(patch("fnscrs_extensions.training.verify_model"))
        self.enterContext(
            patch("fnscrs_extensions.training.load_tokenizer", return_value=ToyTokenizer())
        )
        self.enterContext(
            patch(
                "fnscrs_extensions.training.load_classifier",
                side_effect=lambda *a, **k: tiny_base(),
            )
        )
        self.enterContext(
            patch(
                "fnscrs_extensions.training.train",
                side_effect=lambda args: train_segment(args, 1, 0),
            )
        )
        self.enterContext(
            patch("fnscrs_extensions.evaluation.inference", side_effect=cpu_inference)
        )
        self.enterContext(redirect_stdout(io.StringIO()))
        common = ["toy", "--data", str(data), "--work", str(work)]
        train = ["train", *common, "--model", str(root), "--adapter", str(init), "--arm"]
        main(["audit", "toy", "--data", str(data)])
        main([*train, "E", "--probe", "continuous"])
        main([*train, "E", "--probe", "split", "--until-epoch", "1"])
        main([*train, "E", "--probe", "split", "--from-epoch", "1"])
        main(["verify-probe", "--work", str(work)])
        for arm in "BCDE":
            main([*train, arm])
        main(["freeze", *common])
        lock = read(work / "LOCK.json")
        self.assertEqual(len(lock["F"]["grid"]), 4)
        self.assertEqual(lock["validation"]["targets"], 6)
        test = root / "test.jsonl"
        test.write_bytes(heldout)
        main(["test", *common, "--model", str(root), "--test-file", str(test)])
        report = read(work / "evaluation/complete.json")
        self.assertEqual(report["targets"], 4)
        self.assertEqual(report["lock_sha256"], digest(work / "LOCK.json"))
        self.assertEqual(set(report["metrics"]), set("BCDEF"))
        self.assertEqual(report["results"]["F"]["strength"], lock["F"]["strength"])
