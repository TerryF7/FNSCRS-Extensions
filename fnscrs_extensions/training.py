"""Fine-tune the supplied augmented adapter in single-GPU or two-rank mode."""

import math
import os
from contextlib import nullcontext
from datetime import timedelta
from itertools import islice
from time import perf_counter

import torch
import torch.distributed as dist
from accelerate.utils import set_seed
from peft import PeftModel
from torch.nn.parallel import DistributedDataParallel
from torch.utils.data import DataLoader
from transformers import get_linear_schedule_with_warmup

from .backbone import audit_trainable, load_classifier, load_tokenizer, lora_targets
from .checkpoint import EpochState, verify_epoch
from .data import as_list, collate_inputs, load_corpus, prepare_data
from .method import map_row, weighted_loss
from .protocol import (
    BATCH,
    CONFIG,
    EPOCHS,
    SEED,
    adapter_hashes,
    check,
    digest,
    now,
    objective,
    package_hash,
    read,
    verify_model,
    write_new,
)
from .scoring import evaluation_loader, predict, predictions, score


class Objective(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, labels, offsets, **inputs):
        logits = self.model(**inputs)["logits"]
        return {"loss": weighted_loss(logits, labels, offsets)}


def single_windows(batches, collate, model):
    batches = iter(batches)
    while window := list(islice(batches, BATCH // 2)):
        size = sum(len(samples) for _, samples in window)
        losses = []
        for _, samples in window:
            loss = model(**collate(samples)["input"])["loss"]
            (loss * (len(samples) / size)).backward()
            losses.append(loss.detach())
        yield window[-1][0], size, torch.stack(losses).tolist()


def share_sampler_rng(device):
    # The author sampler draws its permutation from the CPU RNG on epoch entry.
    rng = torch.get_rng_state().to(device)
    dist.broadcast(rng, 0)
    torch.set_rng_state(rng.cpu())


def backward_windows(batches, collate, ddp):
    """Yield complete global updates, including an uneven final update of an epoch."""
    rank = dist.get_rank()
    batches = iter(batches)
    while window := list(islice(batches, BATCH // 2)):
        examples = sum(len(batch) for _, batch in window)
        local_losses = []
        for first in range(0, len(window), 2):
            index = first + rank
            # For an odd tail both ranks must join the final backward collective.
            # The padded rank contributes neither a gradient nor a logged loss.
            batch = window[min(index, len(window) - 1)][1]
            count = len(batch) if index < len(window) else 0
            with ddp.no_sync() if first + 2 < len(window) else nullcontext():
                loss = ddp(**collate(batch)["input"])["loss"]
                (loss * (2 * count / examples)).backward()
            local_losses.append(loss.detach().float())
        local = torch.stack(local_losses)
        parts = [torch.empty_like(local), torch.empty_like(local)]
        dist.all_gather(parts, local)
        losses = torch.stack(parts, dim=1).flatten()[: len(window)]
        if not losses.isfinite().all().item():
            raise FloatingPointError("Nonfinite training loss on a real micro-batch")
        yield window[-1][0], examples, losses.tolist()


def run(model, tokenizer, training, valid, entities, items, out, start, stop, spec):
    """Run only the requested complete epochs. Every path is single-use."""
    rank = dist.get_rank() if dist.is_initialized() else 0
    world = spec["world"]
    device = next(model.parameters()).device
    check(0 <= start < stop <= spec["epochs"] and len(training) == spec["examples"], "Bad segment")
    check((dist.get_world_size() if dist.is_initialized() else 1) == world, "Wrong world size")
    out.mkdir(parents=True, exist_ok=True)
    if rank == 0:
        if start:
            verify_epoch(out, start, spec)
        (out / f"begin-{start + 1:02d}").mkdir()
        if not start:
            write_new(out / "protocol.json", spec)
    if world == 2:
        dist.barrier()
    updates = spec["updates"]
    # The original BF16 branch keeps the AdamW defaults.
    optimizer = torch.optim.AdamW(
        [p for p in model.parameters() if p.requires_grad],
        lr=spec["lr"],
        eps=1e-8,
        weight_decay=0.01,
    )
    scheduler = get_linear_schedule_with_warmup(optimizer, updates, updates * spec["epochs"])
    train_loader = DataLoader(training, batch_size=2, shuffle=True, collate_fn=as_list)
    loader = evaluation_loader(valid, entities, tokenizer, spec["length"])
    item_ids = torch.as_tensor(items, device=device)

    def collate(samples):
        inputs = collate_inputs(samples, tokenizer, device)
        inputs["labels"] = torch.tensor([r["rec"] for r in samples], device=device)
        inputs["offsets"] = [r["offsets"] for r in samples]
        return {"input": inputs}

    wrapped = Objective(model)
    if world == 2:
        wrapped = DistributedDataParallel(
            wrapped,
            device_ids=[device.index] if device.type == "cuda" else None,
            broadcast_buffers=False,
        )
        if not start and rank and device.type == "cuda":
            torch.cuda.manual_seed(SEED + rank)
    state = EpochState(out, spec, rank, model, optimizer, scheduler)
    steps, best, best_adapter = state.start(start)
    for group in optimizer.param_groups:
        check(
            group["eps"] == spec["adam_eps"] == 1e-8 and group["weight_decay"] == 0.01,
            "AdamW differs from the BF16 reference",
        )
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()

    for epoch in range(start + 1, stop + 1):
        # Preserve the pinned trainer's mode after validation for every arm.
        if world == 2:
            share_sampler_rng(device)
        clock = perf_counter()
        steady = None
        seen = 0
        windows = backward_windows if world == 2 else single_windows
        for _, size, losses in windows(enumerate(train_loader), collate, wrapped):
            if not all(map(math.isfinite, losses)):
                raise FloatingPointError("Nonfinite loss")
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, error_if_nonfinite=True)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad()
            seen += size
            steps += 1
            within = steps - (epoch - 1) * updates
            if within == 3:
                steady = perf_counter()
            if not rank and (within <= 3 or within % 50 == 0 or within == updates):
                print(
                    now(),
                    "epoch",
                    epoch,
                    "step",
                    steps,
                    "loss",
                    sum(losses) / len(losses),
                    "elapsed",
                    round(perf_counter() - clock, 2),
                    flush=True,
                )
        check(seen == len(training) and steps == epoch * updates, "Training coverage mismatch")
        train_end = perf_counter()
        model.eval()
        raw = out / f"valid-{epoch:02d}.jsonl.gz"
        payload = [None]
        if rank == 0:
            predict(model, loader, tokenizer, valid, item_ids, raw)
            expected = tuple(spec["expected"])
            payload[0] = score(predictions(raw), expected)
        if world == 2:
            dist.broadcast_object_list(payload, src=0)
        report = payload[0]
        validation_end = perf_counter()
        if not best_adapter or objective(report) > best:
            best, best_adapter = objective(report), f"best-epoch-{epoch:02d}"
            if not rank:
                (out / best_adapter).mkdir()
                model.save_pretrained(out / best_adapter)
        hashes = [state.commit(epoch, steps, best, best_adapter)]
        if world == 2:
            local_hash = hashes[0]
            hashes = [None, None]
            dist.all_gather_object(hashes, local_hash)
        if not rank:
            audit = dict(
                epoch=epoch,
                steps=steps,
                protocol=spec,
                metrics=report,
                best=best,
                best_adapter=best_adapter,
                best_hashes=adapter_hashes(out / best_adapter),
                state_hashes=hashes,
                predictions=raw.name,
                prediction_sha256=digest(raw),
                train_seconds=train_end - clock,
                valid_seconds=validation_end - train_end,
                steady_seconds_per_step=(train_end - steady) / (updates - 3)
                if updates > 3
                else None,
                max_bytes=torch.cuda.max_memory_allocated() if device.type == "cuda" else None,
            )
            audit.update(checkpoint_seconds=perf_counter() - validation_end, committed=now())
            write_new(out / f"epoch-{epoch:02d}.json", audit)
            print(
                now(),
                "epoch",
                epoch,
                "validation hits@10",
                report["hits@10"],
                "selected",
                best_adapter,
                flush=True,
            )
        if world == 2:
            dist.barrier()
    if rank == 0:
        final = verify_epoch(out, stop, spec)
        if stop == spec["epochs"]:
            write_new(out / "complete.json", final)
        print(now(), "verified epoch", stop, "steps", steps, flush=True)


def train(args):
    """All ranks consume the same shuffled global windows and save their own RNG state."""
    world = int(os.environ.get("WORLD_SIZE", 1))
    local = int(os.environ.get("LOCAL_RANK", 0))
    check(
        world in (1, 2) and torch.cuda.device_count() >= world, "Expected one or two visible GPUs"
    )
    check(
        0 <= local < world and local == int(os.environ.get("RANK", 0)), "Single-node training only"
    )
    check(os.environ.get("PYTHONHASHSEED") == str(SEED), "Set PYTHONHASHSEED=42 before startup")
    torch.cuda.set_device(local)
    check(torch.cuda.is_bf16_supported(), "BF16 required")
    if world == 2:
        dist.init_process_group(
            "nccl", device_id=torch.device("cuda", local), timeout=timedelta(minutes=60)
        )
    try:
        train_segment(args, world, local)
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


def train_segment(args, world, local):
    cfg = CONFIG[args.name]
    probe = bool(args.probe)
    epochs = 2 if probe else EPOCHS
    stop = args.stop if args.stop is not None else epochs
    work = args.work
    check(
        not (work / "LOCK.json").exists() and not (work / "evaluation").exists(),
        "This run has already been frozen or tested",
    )
    check(0 <= args.start < stop <= epochs, "Invalid epoch range")
    if probe:
        check(
            args.arm == "E"
            and (args.probe, args.start, stop)
            in {("continuous", 0, 2), ("split", 0, 1), ("split", 1, 2)},
            "Expected continuous E or one half of a split E probe",
        )
    out = work / "probe" / args.probe if probe else work / args.arm
    check(not (out / f"begin-{args.start + 1:02d}").exists(), "Segment already started")
    hashes = adapter_hashes(args.adapter)
    fingerprint = package_hash()
    if not probe:
        receipt = read(work / "probe/verified.json")
        spec = receipt["protocol"]
        check(
            receipt["resume_exact"]
            and receipt["weights_updated"]
            and spec["dataset"] == args.name
            and spec["world"] == world
            and spec["init"] == hashes
            and spec["code"] == fingerprint,
            "A successful probe with the same inputs and runtime is required",
        )
    if not local:
        verify_model(args.model)
    if world == 2:
        dist.barrier()
    set_seed(SEED)
    corpus = load_corpus(args.name, args.data)
    valid = corpus.valid[:64] if probe else corpus.valid
    tokenizer = load_tokenizer(args.model)
    base = load_classifier(
        args.model, tokenizer, len(corpus.entities), torch.bfloat16, device=f"cuda:{local}"
    )
    model = PeftModel.from_pretrained(
        base,
        str(args.adapter),
        is_trainable=True,
        autocast_adapter_dtype=False,
        local_files_only=True,
    )
    audit_trainable(model)
    adapter = model.peft_config["default"]
    check(
        (adapter.r, adapter.lora_alpha, adapter.lora_dropout) == (4, 32, 0.01)
        and set(adapter.target_modules) == set(lora_targets(base)),
        "Unexpected LoRA settings",
    )
    check(adapter_hashes(args.adapter) == hashes, "Initial adapter changed")
    training = prepare_data(
        corpus.real, corpus.turns, corpus.entities, tokenizer, cfg["length"], args.arm, probe
    )
    expected = [len(valid), sum(len(map_row(row, corpus.entities)[1]) for row in valid)]
    check(probe or expected == list(cfg["valid"]), "Wrong validation size")
    spec = dict(
        arm=args.arm,
        dataset=args.name,
        seed=SEED,
        length=cfg["length"],
        lr=cfg["lr"],
        world=world,
        init=hashes,
        code=fingerprint,
        adam_eps=1e-8,
        examples=len(training),
        updates=math.ceil(len(training) / BATCH),
        expected=expected,
        epochs=epochs,
        probe=probe,
    )
    run(
        model,
        tokenizer,
        training,
        valid,
        corpus.entities,
        corpus.items,
        out,
        args.start,
        stop,
        spec,
    )
