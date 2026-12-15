"""Run a miniature E probe on CPU and compare a two-epoch run to a restart."""

import json
import os
import tempfile
from pathlib import Path

os.environ["HF_HUB_OFFLINE"] = "1"

import torch
from peft import LoraConfig, get_peft_model
from transformers import Qwen3_5ForSequenceClassification, Qwen3_5TextConfig, set_seed

from fnscrs_extensions.backbone import audit_trainable, lora_targets
from fnscrs_extensions.checkpoint import verify_probe
from fnscrs_extensions.data import prepare_data
from fnscrs_extensions.method import training_turns
from fnscrs_extensions.training import run


class ToyTokenizer:
    pad_token_id = 0

    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"]

    def encode(self, rendered, **kwargs):
        return [1, int(rendered) + 2, 31]

    def pad(self, batch, **kwargs):
        ids = batch["input_ids"]
        return {"input_ids": ids, "attention_mask": [[1] * len(row) for row in ids]}


def tiny_base():
    set_seed(42)
    config = Qwen3_5TextConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=48,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=16,
        pad_token_id=0,
        use_cache=False,
        num_labels=105,
        problem_type="single_label_classification",
    )
    return Qwen3_5ForSequenceClassification(config)


def tiny_qwen():
    model = tiny_base()
    lora = LoraConfig(
        task_type="SEQ_CLS",
        r=4,
        lora_alpha=32,
        lora_dropout=0.01,
        target_modules=lora_targets(model),
        modules_to_save=["score"],
    )
    model = get_peft_model(model, lora, autocast_adapter_dtype=False)
    audit_trainable(model)
    return model


def toy_rows(start, stop):
    return [
        dict(context=[str(i)], rec=["1", "2"], entity=["0"], dialog_id=i, turn_id=0)
        for i in range(start, stop)
    ]


def toy_run(out, start, stop, world=1):
    model = tiny_qwen()
    entities = {str(i): i for i in range(105)}
    items = list(range(102))
    real = toy_rows(0, 15)
    valid = toy_rows(15, 18)
    real[-1]["rec"] = ["1"]
    aug = [dict(r, rec=["1", "6", "3", "5", "4"]) for r in real]
    tokenizer = ToyTokenizer()
    turns = list(training_turns(real, aug, entities, set(items)))
    dataset = prepare_data(real, turns, entities, tokenizer, 16, "E", True)
    spec = dict(
        world=world,
        epochs=2,
        examples=29,
        updates=2,
        expected=[3, 6],
        arm="E",
        lr=1.0e-4,
        length=16,
        probe=True,
        adam_eps=1e-8,
    )
    run(model, tokenizer, dataset, valid, entities, items, out, start, stop, spec)


def main():
    torch.set_num_threads(2)
    with tempfile.TemporaryDirectory() as temp:
        root = Path(temp)
        toy_run(root / "continuous", 0, 2)
        toy_run(root / "split", 0, 1)
        toy_run(root / "split", 1, 2)
        proof = verify_probe(root)
        print(json.dumps({k: proof[k] for k in ("resume_exact", "weights_updated", "final_step")}))


if __name__ == "__main__":
    main()
