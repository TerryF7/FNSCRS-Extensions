"""Replay validation, freeze selection, and test each distinct adapter once."""

import gc
import math

from .data import read_split
from .method import Collaborative
from .paired import paired
from .protocol import (
    ARMS,
    BATCH,
    CONFIG,
    EPOCHS,
    INPUTS,
    SEED,
    STRENGTHS,
    adapter_hashes,
    check,
    digest,
    now,
    objective,
    package_hash,
    read,
    select_epoch,
    verified,
    verify_model,
    write_new,
)
from .scoring import (
    check_rows,
    choose_fusion,
    evaluation_loader,
    predict,
    predictions,
    score,
    verify_metrics,
)


def validate_arm(work, arm, spec, valid, entities, movies):
    folder = work / arm
    check((folder / "complete.json").is_file(), f"{arm} did not finish normally")
    check(read(folder / "protocol.json") == spec and not spec["probe"], "Wrong experiment")
    reports = []
    best_records = None
    for epoch in range(1, EPOCHS + 1):
        row = read(folder / f"epoch-{epoch:02d}.json")
        check(
            row["protocol"] == spec
            and row["epoch"] == epoch
            and row["steps"] == epoch * spec["updates"]
            and row["predictions"] == f"valid-{epoch:02d}.jsonl.gz",
            "Bad epoch",
        )
        path = verified(folder / f"valid-{epoch:02d}.jsonl.gz", row["prediction_sha256"])
        records = list(predictions(path))
        check_rows(records, valid, entities, movies)
        verify_metrics(score(records, tuple(spec["expected"])), row["metrics"])
        if not reports or objective(row["metrics"]) > max(objective(r["metrics"]) for r in reports):
            best_records = records
        reports.append(row)
    selected, final = select_epoch(reports), reports[-1]
    check(final == read(folder / "complete.json"), "Missing final receipt")
    check(
        selected["best_adapter"] == final["best_adapter"] == f"best-epoch-{selected['epoch']:02d}"
        and objective(selected["metrics"]) == tuple(final["best"]),
        "Selection mismatch",
    )
    check(
        adapter_hashes(folder / final["best_adapter"])
        == final["best_hashes"]
        == selected["best_hashes"],
        "Selected weights changed",
    )
    return best_records, dict(
        epoch=selected["epoch"],
        adapter=final["best_adapter"],
        hashes=final["best_hashes"],
        validation=selected["metrics"],
        validation_sha256=selected["prediction_sha256"],
        trace=[
            {
                k: v
                for k, v in r["metrics"].items()
                if k in ("hits@10", "ndcg@10", "recall@1", "recall@10", "recall@50")
            }
            for r in reports
        ],
    )


def freeze(work, name, corpus):
    """Do not take a test file argument or load a model at this stage."""
    check(
        not any((work / p).exists() for p in ("LOCK.json", "LOCK.sha256", "evaluation")),
        "Already frozen or tested",
    )
    probe = read(work / "probe/verified.json")
    check(probe["resume_exact"] and probe["weights_updated"], "Unverified probe")
    cfg = CONFIG[name]
    spec = dict(
        probe["protocol"],
        probe=False,
        epochs=EPOCHS,
        examples=cfg["train"],
        expected=list(cfg["valid"]),
        updates=math.ceil(cfg["train"] / BATCH),
    )
    check(
        spec["dataset"] == name
        and spec["seed"] == SEED
        and spec["world"] in (1, 2)
        and spec["adam_eps"] == 1e-8
        and spec["length"] == cfg["length"]
        and spec["lr"] == cfg["lr"]
        and spec["code"] == package_hash(),
        "Unexpected protocol",
    )
    movies = set(corpus.items)
    cf = Collaborative(corpus.turns, movies)
    selected, records = {}, {}
    for arm in ARMS:
        records[arm], selected[arm] = validate_arm(
            work, arm, dict(spec, arm=arm), corpus.valid, corpus.entities, movies
        )
    fusion = choose_fusion(records["E"], cfg["valid"], cf)
    metrics = {arm: row["validation"] for arm, row in selected.items()}
    verify_metrics(fusion["grid"][0]["validation"], metrics["E"])
    metrics["F"] = fusion["validation"]
    lock = dict(
        dataset=name,
        seed=SEED,
        code=spec["code"],
        init=spec["init"],
        selected=selected,
        F=fusion,
        frozen=now(),
        test_sha256=INPUTS["datasets"][name]["splits"]["test"]["sha256"],
        validation=paired(records, cf, fusion["strength"], metrics),
    )
    write_new(work / "LOCK.json", lock)
    with (work / "LOCK.sha256").open("x", encoding="utf-8") as f:
        f.write(f"{digest(work / 'LOCK.json')}  LOCK.json\n")
    return lock


def locked(work, name):
    manifest = (work / "LOCK.sha256").read_text(encoding="utf-8").splitlines()
    check(manifest == [f"{digest(work / 'LOCK.json')}  LOCK.json"], "Broken lock")
    lock = read(work / "LOCK.json")
    check(
        lock["dataset"] == name
        and lock["seed"] == SEED
        and lock["code"] == package_hash()
        and set(lock["selected"]) == set(ARMS)
        and lock["F"]["strength"] in STRENGTHS
        and lock["test_sha256"] == INPUTS["datasets"][name]["splits"]["test"]["sha256"],
        "Unexpected lock",
    )
    for arm, entry in lock["selected"].items():
        check(
            entry["epoch"] in range(1, EPOCHS + 1)
            and entry["adapter"] == f"best-epoch-{entry['epoch']:02d}",
            "Wrong adapter path",
        )
        check(adapter_hashes(work / arm / entry["adapter"]) == entry["hashes"], "Weight drift")
    return lock


def inference(model_path, corpus, rows, length):
    """Load a single base at a time. Return a scorer for a local PEFT checkpoint."""
    import torch
    from peft import PeftModel

    from .backbone import load_classifier, load_tokenizer

    check(torch.cuda.is_available() and torch.cuda.is_bf16_supported(), "BF16 GPU required")
    verify_model(model_path)
    tokenizer = load_tokenizer(model_path)
    loader = evaluation_loader(rows, corpus.entities, tokenizer, length)
    items = torch.as_tensor(corpus.items, device="cuda")

    def run(adapter, raw):
        base = load_classifier(model_path, tokenizer, len(corpus.entities), torch.bfloat16)
        model = PeftModel.from_pretrained(
            base, str(adapter), autocast_adapter_dtype=False, local_files_only=True
        )
        predict(model, loader, tokenizer, rows, items, raw)
        del model, base
        gc.collect()
        torch.cuda.empty_cache()

    return run


def test_once(work, name, corpus, model_path, heldout):
    """Claim the output directory before inference. A partial run cannot be overwritten."""
    lock = locked(work, name)
    out = work / "evaluation"
    if out.exists():
        raise FileExistsError(out)
    cfg = CONFIG[name]
    rows = read_split(name, "test", heldout, corpus.entities)
    seen_dialogues = {r["dialog_id"] for r in corpus.real + corpus.valid}
    check(not seen_dialogues & {r["dialog_id"] for r in rows}, "Test dialogue overlap")
    run = inference(model_path, corpus, rows, cfg["length"])
    out.mkdir()
    seen, results, records, metrics = {}, {}, {}, {}
    for arm in ARMS:
        entry = lock["selected"][arm]
        identity = tuple(sorted(entry["hashes"].items()))
        if identity in seen:
            source = seen[identity]
            records[arm], metrics[arm] = records[source], metrics[source]
            results[arm] = dict(reuse=source)
            continue
        raw = out / f"{arm}.jsonl.gz"
        run(work / arm / entry["adapter"], raw)
        records[arm] = list(predictions(raw))
        check_rows(records[arm], rows, corpus.entities, set(corpus.items))
        metrics[arm] = score(records[arm], cfg["test"])
        results[arm] = dict(predictions=raw.name, sha256=digest(raw))
        write_new(out / f"{arm}.json", dict(**results[arm], metrics=metrics[arm]))
        seen[identity] = arm
    cf = Collaborative(corpus.turns, set(corpus.items))
    strength = lock["F"]["strength"]
    metrics["F"] = score(records["E"], cfg["test"], cf, strength)
    check(metrics["F"]["hits@50"] == metrics["E"]["hits@50"], "Changed R@50")
    results["F"] = dict(source="E", strength=strength)
    summary = paired(records, cf, strength, metrics)
    check(locked(work, name) == lock, "Test lock changed")
    verified(heldout, lock["test_sha256"])
    report = dict(
        created=now(),
        dataset=name,
        seed=SEED,
        results=results,
        metrics=metrics,
        test_sha256=lock["test_sha256"],
        lock_sha256=digest(work / "LOCK.json"),
        **summary,
    )
    write_new(out / "complete.json", report)
    return report
