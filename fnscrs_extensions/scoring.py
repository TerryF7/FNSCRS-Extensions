"""Native top-100 evaluation with history filtering and per-label metrics."""

import gzip
import json
import math
from collections import Counter

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import as_list, collate_inputs, encode_dialogue
from .method import map_row
from .protocol import STRENGTHS, check, objective

CUTOFFS = (1, 5, 10, 25, 50)


def check_rows(records, rows, entities, movies):
    """Bind prediction order, history, label occurrences and catalogue to source rows."""
    for idx, (record, row) in enumerate(zip(records, rows, strict=True)):
        check(
            record["index"] == idx
            and all(record[key] == row[key] for key in ("dialog_id", "turn_id")),
            "Row identity changed",
        )
        history, _ = map_row(row, entities)
        check(tuple(record["history"]) == history, "Changed history")
        check(set(record["top100"]) <= movies, "Non-movie candidate")
        check(
            record["labels"] == [entities[x] for x in row["rec"] if x in entities],
            "Changed label occurrences",
        )


def ranking(record, cf=None, strength=0):
    ids, values, history = record["top100"], record["logits"], set(record["history"])
    check(len(ids) == len(set(ids)) == len(values) == 100, "Incomplete top 100")
    check(
        all(map(math.isfinite, values)) and values == sorted(values, reverse=True),
        "Invalid prediction scores",
    )
    kept = [i for i in ids if i not in history]
    if not strength:
        return kept, False
    check(cf is not None, "Reranking requires real training statistics")
    scores = [s for i, s in zip(ids, values, strict=True) if i not in history]
    ranked = cf.rerank(kept, scores, history, strength)
    check(
        set(ranked[:50]) == set(kept[:50]) and ranked[50:] == kept[50:],
        "Reranking changed candidate membership",
    )
    return ranked, ranked[:10] != kept[:10]


def targets(record):
    return [i for i in record["labels"] if i != -100 and i not in record["history"]]


def score(records, expected, cf=None, strength=0):
    """Aggregate each eligible label occurrence. A short ranking remains short."""
    freq = {k: Counter() for k in CUTOFFS}
    hits, ndcg, mrr = Counter(), Counter(), Counter()
    rows = count = changed = 0
    for record in records:
        check(record["index"] == rows, "Missing or repeated prediction row")
        order, moved = ranking(record, cf, strength)
        rows += 1
        changed += int(moved)
        positions = {i: rank for rank, i in enumerate(order, start=1)}
        for item in targets(record):
            count += 1
            rank = positions.get(item, math.inf)
            for k in CUTOFFS:
                freq[k].update(order[:k])
                if rank <= k:
                    hits[k] += 1
                    ndcg[k] += 1 / math.log2(rank + 1)
                    mrr[k] += 1 / rank
    check((rows, count) == tuple(expected) and count > 0, f"Unexpected rows/labels {rows}/{count}")
    result = dict(rows=rows, count=count, changed_top10_rows=changed)
    for k in CUTOFFS:
        result[f"hits@{k}"] = hits[k]
        result[f"recall@{k}"] = hits[k] / count
        result[f"ndcg@{k}"] = ndcg[k] / count
        result[f"mrr@{k}"] = mrr[k] / count
        result[f"coverage@{k}"] = len(freq[k])
        p = np.asarray(list(freq[k].values()), dtype=np.float64)
        if p.size:
            p /= p.sum()
        result[f"entropy@{k}"] = float(-np.sum(p * np.log2(p)))
    return result


def verify_metrics(actual, saved):
    check(actual.keys() == saved.keys(), "Metric fields changed")
    for field, value in actual.items():
        # CPU implementations of log2 may round entropy differently.
        if field.startswith("entropy@"):
            check(math.isclose(value, saved[field], abs_tol=1e-12, rel_tol=0), "Entropy drift")
        else:
            check(value == saved[field], f"Metric replay mismatch for {field}")


def choose_fusion(records, expected, cf):
    records = list(records)
    grid = [dict(strength=s, validation=score(records, expected, cf, s)) for s in STRENGTHS]
    check(len({r["validation"]["hits@50"] for r in grid}) == 1, "Changed R@50")
    return dict(**max(grid, key=lambda row: objective(row["validation"])), grid=grid)


def evaluation_loader(rows, entities, tokenizer, length):
    samples = [
        dict(
            index=i,
            ids=encode_dialogue(tokenizer, row["context"], length),
            history=list(map_row(row, entities)[0]),
            labels=[entities[x] for x in row["rec"] if x in entities],
        )
        for i, row in enumerate(rows)
    ]
    return DataLoader(samples, batch_size=2, collate_fn=as_list)


@torch.no_grad()
def predict(model, loader, tokenizer, rows, item_ids, path):
    model.eval()
    with gzip.open(path, "xt", encoding="utf-8") as stream:
        for samples in loader:
            inputs = collate_inputs(samples, tokenizer, item_ids.device)
            logits = model(**inputs)["logits"][:, item_ids]
            check(torch.isfinite(logits).all().item(), "Nonfinite movie logits")
            values, order = torch.topk(logits, k=100, dim=-1)
            for sample, top, scores in zip(
                samples, item_ids[order].tolist(), values.tolist(), strict=True
            ):
                index = sample["index"]
                row = rows[index]
                data = dict(
                    index=index,
                    dialog_id=row["dialog_id"],
                    turn_id=row["turn_id"],
                    history=sample["history"],
                    labels=sample["labels"],
                    top100=top,
                    logits=scores,
                )
                stream.write(json.dumps(data, allow_nan=False, separators=(",", ":")) + "\n")


def predictions(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        for line in stream:
            yield json.loads(line)
