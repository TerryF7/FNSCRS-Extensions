"""Offline tests of the actual trainer with a randomly initialized, tiny Qwen."""

import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path

import torch

if not all(find_spec(name) for name in ("peft", "accelerate", "transformers")):
    raise unittest.SkipTest("Install requirements.txt dependencies to test Qwen integration")

from peft import PeftModel

from examples.tiny_qwen import ToyTokenizer, tiny_base, tiny_qwen, toy_rows, toy_run
from fnscrs_extensions.checkpoint import verify_epoch, verify_probe
from fnscrs_extensions.protocol import read
from fnscrs_extensions.scoring import evaluation_loader, predict, predictions
from fnscrs_extensions.training import Objective


class RuntimeChecks(unittest.TestCase):
    def test_reload_selected_adapter_and_raw_logits(self):
        with tempfile.TemporaryDirectory() as d:
            out = Path(d)
            toy_run(out, 0, 2)
            chosen = read(out / "complete.json")["best_adapter"]
            adapter = PeftModel.from_pretrained(
                tiny_base(), str(out / chosen), local_files_only=True, autocast_adapter_dtype=False
            )
            rows = toy_rows(15, 18)
            tokenizer = ToyTokenizer()
            loader = evaluation_loader(rows, {str(i): i for i in range(105)}, tokenizer, 16)
            raw = out / "check.jsonl.gz"
            predict(adapter, loader, tokenizer, rows, torch.arange(102), raw)
            original = out / f"valid-{chosen[-2:]}.jsonl.gz"
            self.assertEqual(list(predictions(raw)), list(predictions(original)))

    def test_original_qwen_ce(self):
        model = tiny_qwen().eval()
        x = dict(input_ids=torch.tensor([[1, 2, 3], [2, 3, 0]]), labels=torch.tensor([1, 3]))
        ref = model(**x).loss
        arm_b = Objective(model)(**x, offsets=[(), ()])["loss"]
        params = [p for p in model.parameters() if p.requires_grad]
        torch.testing.assert_close(ref, arm_b, rtol=0, atol=0)
        torch.testing.assert_close(
            torch.autograd.grad(ref, params), torch.autograd.grad(arm_b, params), rtol=0, atol=0
        )

    def test_interrupted_training(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            toy_run(root / "continuous", 0, 2)
            out = root / "split"
            toy_run(out, 0, 1)
            self.assertFalse((out / "complete.json").exists())
            toy_run(out, 1, 2)
            self.assertTrue(verify_probe(root)["resume_exact"])
            final = read(out / "complete.json")
            saved = torch.load(out / "state-02-rank0.pt", map_location="cpu", weights_only=True)
            self.assertEqual(saved["optimizer"]["param_groups"][0]["eps"], 1e-8)
            self.assertEqual(len(list(predictions(out / final["predictions"]))), 3)
            with self.assertRaises(ValueError):
                verify_epoch(out, 2, dict(final["protocol"], arm="C"))
            with (out / final["predictions"]).open("ab") as stream:
                stream.write(b"changed")
            with self.assertRaises(ValueError):
                verify_epoch(out, 2, final["protocol"])


if __name__ == "__main__":
    unittest.main()
