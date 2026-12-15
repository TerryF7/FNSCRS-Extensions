"""Paired target-level changes with whole-dialogue bootstrap intervals."""

import numpy as np

from .protocol import ARMS, check
from .scoring import ranking, targets

CONTRASTS = ("E-B", "C-B", "D-C", "E-D", "F-E")
DRAWS = 10_000
BOOTSTRAP_SEED = 20261202


def paired(records, cf, strength, metrics):
    """Use the same sampled dialogues and the same label occurrences for every arm."""
    reference = records["E"]
    labels = [
        (str(row["dialog_id"]), row["index"], item) for row in reference for item in targets(row)
    ]
    check(labels, "Empty target set")
    dialogues = sorted({d for d, _, _ in labels})
    lookup = {d: i for i, d in enumerate(dialogues)}
    group = np.array([lookup[d] for d, _, _ in labels])
    n = len(dialogues)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    draws = rng.multinomial(n, np.full(n, 1 / n), size=DRAWS)
    totals = draws @ np.bincount(group)
    hits, scores, means = {}, {}, {}
    fields = ("recall@10", "ndcg@10")
    for arm in ARMS + "F":
        rows = records["E" if arm == "F" else arm]
        top = []
        for ref, row in zip(reference, rows, strict=True):
            check(
                all(
                    row[k] == ref[k] for k in ("index", "dialog_id", "turn_id", "labels", "history")
                ),
                "Paired samples differ",
            )
            order, _ = ranking(row, cf, strength if arm == "F" else 0)
            top.append({item: r for r, item in enumerate(order[:10], start=1)})
        ranks = np.array([top[index].get(item, np.inf) for _, index, item in labels])
        hits[arm] = np.isfinite(ranks)
        values = np.column_stack([hits[arm], 1 / np.log2(1 + ranks)])
        grouped = np.zeros((n, 2))
        np.add.at(grouped, group, values)
        means[arm] = values.mean(axis=0)
        check(
            metrics[arm]["count"] == len(labels)
            and all(
                abs(metrics[arm][field] - value) < 1e-12
                for field, value in zip(fields, means[arm], strict=True)
            ),
            "Independent ranking check failed",
        )
        scores[arm] = (draws @ grouped) / totals[:, None]
    contrasts = {}
    for key in CONTRASTS:
        a, b = key.split("-")
        changes = 100 * (scores[a] - scores[b])
        ci = np.quantile(changes, [0.025, 0.975], axis=0).T
        diff = 100 * (means[a] - means[b])
        entry = {a: int((hits[a] & ~hits[b]).sum()), b: int((hits[b] & ~hits[a]).sum())}
        for j, field in enumerate(fields):
            entry[field] = dict(difference_pp=float(diff[j]), ci95_pp=ci[j].tolist())
        contrasts[key] = entry
    return dict(
        paired_contrasts=contrasts,
        dialogues=n,
        turns=len({i for _, i, _ in labels}),
        targets=len(labels),
        bootstrap_draws=DRAWS,
        bootstrap_seed=BOOTSTRAP_SEED,
    )
