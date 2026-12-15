"""Load only requested splits and expand the real training labels in release order."""

import json
from collections import defaultdict
from dataclasses import dataclass

import torch

from .method import Collaborative, Turn, attach_offsets, map_row, training_turns
from .protocol import CONFIG, INPUTS, check, read, verified


@dataclass
class Corpus:
    entities: dict[str, int]
    items: list[int]
    real: list[dict]
    valid: list[dict]
    turns: list[Turn]


def read_split(name, split, path, entities):
    metadata = INPUTS["datasets"][name]["splits"][split]
    with verified(path, metadata["sha256"]).open(encoding="utf-8") as source:
        rows = [json.loads(line) for line in source]
    check(len(rows) == metadata["rows"], f"Wrong {split} row count")
    targets = sum(len(map_row(r, entities)[1]) for r in rows)
    check(targets == metadata["remaining_targets"], f"Wrong {split} label count")
    return rows


def load_corpus(name, data):
    """Test data must be kept separately. Only training and validation are read here."""
    info = INPUTS["datasets"][name]
    files = info["splits"]
    check(not (data / files["test"]["file"]).exists(), "Move the test split outside --data")

    def mapping(file):
        return read(verified(data / file, info["mapping"][file]))

    entities, items = mapping("entity2id.json"), mapping("item_ids.json")
    check(set(entities.values()) == set(range(len(entities))), "Non-contiguous entity IDs")
    check(
        len(items) == len(set(items)) >= 100 and set(items) <= set(entities.values()),
        "Invalid item catalogue",
    )
    real, augmented, valid = [
        read_split(name, split, data / files[split]["file"], entities)
        for split in ("train", "aug", "valid")
    ]
    check(not {r["dialog_id"] for r in real} & {r["dialog_id"] for r in valid}, "Split overlap")
    turns = list(training_turns(real, augmented, entities, set(items)))
    check(sum(len(t.gold) for t in turns) == CONFIG[name]["train"], "Training size mismatch")
    return Corpus(entities, items, real, valid, turns)


def later_training_overlap(corpus):
    """Diagnostic only. These future-turn counts never enter an example or the reranker."""
    movies = set(corpus.items)
    dialogues = defaultdict(list)
    for row, turn in zip(corpus.real, corpus.turns, strict=True):
        dialogues[row["dialog_id"]].append((int(row["turn_id"]), turn))
    eligible = first = last = 0
    for rows in dialogues.values():
        later = set()
        for _, turn in sorted(rows, key=lambda pair: pair[0], reverse=True):
            other = later.difference(turn.gold)
            if turn.gold and other and len(turn.extra) >= 10:
                eligible += 1
                first += len(other.intersection(turn.extra[:5]))
                last += len(other.intersection(turn.extra[-5:]))
            later.update(movies.intersection(turn.gold))
    return dict(turns=eligible, first_5=first, last_5=last)


def describe(corpus):
    turns = [t for t in corpus.turns if t.gold]
    cf = Collaborative(turns, set(corpus.items))
    observed = multi = 0
    for row in corpus.valid:
        history, gold = map_row(row, corpus.entities)
        multi += len(gold) if len(set(gold)) > 1 else 0
        observed += sum(any(item in cf.rows.get(h, {}) for h in history) for item in gold)
    return {
        "candidates": len(corpus.items),
        "training_turns": len(turns),
        "training_labels": sum(len(t.gold) for t in turns),
        "multiple_positives": sum(len(set(t.gold)) > 1 for t in turns),
        "matched": sum(t.pairing == "matched" for t in turns),
        "missing": sum(t.pairing == "missing" for t in turns),
        "ambiguous": sum(t.pairing == "ambiguous" for t in turns),
        "with_extra": sum(bool(t.extra) for t in turns),
        "position_sensitive_labels": sum(len(t.gold) for t in turns if len(t.extra) > 1),
        "validation_rows": len(corpus.valid),
        "validation_labels": sum(len(map_row(r, corpus.entities)[1]) for r in corpus.valid),
        "validation_multi_labels": multi,
        "validation_seen_pairs": observed,
        "later_training_overlap": later_training_overlap(corpus),
    }


def encode_dialogue(tokenizer, context, length):
    check(bool(context) and len(context) % 2 == 1, "Dialogue must end with a user message")
    messages = [
        {"role": "assistant", "content": text}
        if i % 2
        else {"role": "user", "content": text or "Hello."}
        for i, text in enumerate(context)
    ]
    prompt = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False, enable_thinking=False
    )
    ids = tokenizer.encode(prompt, truncation=True, max_length=length, add_special_tokens=False)
    check(ids and tokenizer.pad_token_id not in ids, "Unexpected tokenization")
    return ids


def prepare_data(real, turns, entities, tokenizer, length, arm, probe=False):
    samples = []
    for row in real:
        history, targets = map_row(row, entities)
        if targets:
            ids = encode_dialogue(tokenizer, row["context"], length)
            samples.extend(dict(ids=ids, entity=history, rec=target) for target in targets)
    attach_offsets(samples, turns, arm)
    return samples[:253] if probe else samples


def collate_inputs(samples, tokenizer, device):
    batch = tokenizer.pad(
        {"input_ids": [s["ids"] for s in samples]}, padding=True, pad_to_multiple_of=8
    )
    return {key: torch.as_tensor(value, device=device) for key, value in batch.items()}


def as_list(samples):
    """Keep variable-length labels and sparse offsets until the micro-batch is used."""
    return samples
