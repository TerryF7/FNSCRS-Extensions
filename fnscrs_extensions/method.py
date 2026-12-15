"""Training-only negative weights and history-based reranking for FNSCRS."""

from collections import Counter, defaultdict
from dataclasses import dataclass
import math

import torch
from torch.nn.functional import cross_entropy


@dataclass(frozen=True)
class Turn:
    history: tuple
    gold: tuple
    extra: tuple = ()
    pairing: str = "missing"


def key(row):
    # The synthetic file has neither dialog IDs nor turn IDs. Do not zip files.
    return tuple(row["context"]), tuple(row["entity"])


def map_row(row, entities):
    history = tuple(entities[x] for x in row["entity"] if x in entities)
    seen = set(history)
    # Keep all label occurrences, including mapped non-catalogue IDs, as in DatasetForRec.
    targets = tuple(entities[x] for x in row["rec"] if x in entities and entities[x] not in seen)
    return history, targets


def training_turns(real, augmented, entities, movies):
    counts = Counter(map(key, real))
    by_key = defaultdict(list)
    for row in augmented:
        by_key[key(row)].append(map_row(row, entities)[1])
    for row in real:
        history, gold = map_row(row, entities)
        matches = by_key.get(key(row), ())
        if counts[key(row)] != 1 or len(matches) > 1:
            yield Turn(history, gold, pairing="ambiguous")
        elif not matches:
            yield Turn(history, gold)
        else:
            # Positives override synthetic labels. Keep release order after exclusions.
            extra = tuple(i for i in dict.fromkeys(matches[0]) if i in movies and i not in gold)
            yield Turn(history, gold, extra, "matched")


def log_weights(turn, target, arm):
    """Sparse additive corrections to the full entity logits for one positive."""
    if arm not in ("B", "C", "D", "E") or target not in turn.gold:
        raise ValueError("Expected one real training label and a training arm B–E")
    if arm == "B":
        return ()
    offsets = [(i, -math.inf) for i in dict.fromkeys(turn.gold) if i != target]
    if arm in ("D", "E"):
        n = len(turn.extra)
        for j, movie in enumerate(turn.extra):
            # Match D's mean weight even for an odd-length list or a singleton.
            side = 2 * j + 1 - n
            weight = 0.5 if arm == "D" or side == 0 else (0.25 if side < 0 else 0.75)
            offsets.append((movie, math.log(weight)))
    return tuple(offsets)


def attach_offsets(dataset, turns, arm):
    """Check the author's actual label expansion before adding any supervision."""
    pairs = ((turn, target) for turn in turns for target in turn.gold)
    for record, (turn, target) in zip(dataset, pairs, strict=True):
        if record["rec"] != target or tuple(record["entity"]) != turn.history:
            raise ValueError("Author dataset and supervision order differ")
        record["offsets"] = log_weights(turn, target, arm)


def weighted_loss(logits, labels, offsets):
    """Use the same dtype and reduction as Qwen's single-label classification loss."""
    if len(offsets) != len(labels):
        raise ValueError("Mismatched batch")
    changes = [(r, i, x) for r, pairs in enumerate(offsets) for i, x in pairs]
    if changes:
        rows, columns, values = zip(*changes)
        indices = torch.tensor([rows, columns], device=logits.device, dtype=torch.long)
        logits = logits.clone()
        logits[indices[0], indices[1]] += logits.new_tensor(values)
    return cross_entropy(logits, labels)


class Collaborative:
    """Directed history-to-recommendation counts, fitted only on real training data."""

    def __init__(self, turns, movies):
        self.rows = defaultdict(Counter)
        self.support = Counter()
        self.frequency = Counter()
        for turn in turns:
            targets = set(turn.gold) & movies
            if not targets:
                continue
            self.frequency.update(targets)
            for h in set(turn.history) & movies:
                self.support[h] += 1
                self.rows[h].update(targets)

    def rerank(self, ranking, logits, history, strength):
        """Mix normalized scores within the already filtered first 50 only."""
        if not 0 <= strength <= 1 or len(ranking) != len(logits):
            raise ValueError("Invalid fusion input")
        n = min(len(ranking), 50)
        if n < 2 or not strength:
            return ranking
        sources = sorted(set(history) & self.support.keys())
        if not sources:
            return ranking
        cf = [sum(self.rows[h][i] / math.sqrt((self.support[h] + 10) *
                                                (self.frequency[i] + 10))
                  for h in sources) for i in ranking[:n]]
        if max(cf) == min(cf):
            return ranking
        z = logits[:n]
        mass = [math.exp(x - max(z)) for x in z]
        total = sum(mass)
        uncertainty = -sum(p * math.log(p) for p in (m / total for m in mass) if p) / math.log(n)
        reliability = 1 - math.prod(10 / (10 + self.support[h]) for h in sources)
        alpha = strength * reliability * min(uncertainty, 1.0)
        z0, zspan = min(z), max(z) - min(z) or 1.0
        c0, cspan = min(cf), max(cf) - min(cf)
        scores = [(1 - alpha) * (s - z0) / zspan + alpha * (c - c0) / cspan
                  for s, c in zip(z, cf)]
        order = sorted(range(n), key=scores.__getitem__, reverse=True)
        return [ranking[j] for j in order] + ranking[n:]
