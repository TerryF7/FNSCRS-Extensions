"""Epoch-boundary restart and independent continuous-vs-resumed probe checks."""

import os
import random

import numpy as np
import torch

from .protocol import adapter_hashes, check, digest, now, read, verified
from .scoring import predictions


def checkpoint_path(out, epoch, rank):
    return out / f"state-{epoch:02d}-rank{rank}.pt"


def verify_epoch(out, epoch, spec):
    report = read(out / f"epoch-{epoch:02d}.json")
    check(report["protocol"] == spec and report["epoch"] == epoch, "Run protocol changed")
    check(report["steps"] == epoch * spec["updates"], "Incomplete epoch")
    check(
        report["best_adapter"] in {f"best-epoch-{i:02d}" for i in range(1, epoch + 1)},
        "Invalid selection path",
    )
    check(report["best_hashes"] == adapter_hashes(out / report["best_adapter"]), "Changed adapter")
    check(report["predictions"] == f"valid-{epoch:02d}.jsonl.gz", "Wrong validation file")
    for rank in range(spec["world"]):
        verified(checkpoint_path(out, epoch, rank), report["state_hashes"][rank])
    verified(out / report["predictions"], report["prediction_sha256"])
    return report


class EpochState:
    def __init__(self, out, spec, rank, model, optimizer, scheduler):
        self.out = out
        self.spec = spec
        self.rank = rank
        self.model = model
        self.parameters = {n: p for n, p in model.named_parameters() if p.requires_grad}
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = next(model.parameters()).device

    def start(self, epoch):
        if not epoch:
            return 0, None, None
        receipt = read(self.out / f"epoch-{epoch:02d}.json")
        state = load_state(self.out, epoch, self.rank)
        check(
            state["protocol"] == self.spec
            and state["epoch"] == epoch
            and state["rank"] == self.rank
            and state["steps"] == epoch * self.spec["updates"],
            "Resume options or position changed",
        )
        check(
            state["best_adapter"] == receipt["best_adapter"]
            and state["best"] == tuple(receipt["best"]),
            "Selection state changed",
        )
        check(self.parameters.keys() == state["weights"].keys(), "Trainable parameter mismatch")
        with torch.no_grad():
            for name, param in self.parameters.items():
                param.copy_(state["weights"][name])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.model.train(state["training"])
        random.setstate(state["python_rng"])
        generator, keys, *rest = state["numpy_rng"]
        np.random.set_state((generator, np.asarray(keys, dtype="uint32"), *rest))
        torch.set_rng_state(state["torch_rng"])
        if self.device.type == "cuda":
            torch.cuda.set_rng_state(state["cuda_rng"], device=self.device)
        return state["steps"], state["best"], state["best_adapter"]

    def commit(self, epoch, steps, best, best_adapter):
        # Encode the NumPy RNG as builtins so the whole state supports weights_only loading.
        generator, keys, *rest = np.random.get_state()
        payload = dict(
            protocol=self.spec,
            epoch=epoch,
            rank=self.rank,
            steps=steps,
            best=best,
            best_adapter=best_adapter,
            training=self.model.training,
            weights={key: p.detach().cpu() for key, p in self.parameters.items()},
            optimizer=self.optimizer.state_dict(),
            scheduler=self.scheduler.state_dict(),
            python_rng=random.getstate(),
            numpy_rng=(generator, keys.tolist(), *rest),
            torch_rng=torch.get_rng_state(),
            cuda_rng=torch.cuda.get_rng_state(self.device) if self.device.type == "cuda" else None,
        )
        path = checkpoint_path(self.out, epoch, self.rank)
        with path.open("xb") as stream:
            torch.save(payload, stream)
            stream.flush()
            os.fsync(stream.fileno())
        # A partial write is never resumable without a matching epoch receipt.
        return digest(path)


def load_state(folder, epoch, rank):
    report = read(folder / f"epoch-{epoch:02d}.json")
    path = verified(checkpoint_path(folder, epoch, rank), report["state_hashes"][rank])
    return torch.load(path, weights_only=True, map_location="cpu", mmap=True)


def assert_same(left, right, field="state"):
    check(type(left) is type(right), f"Type changed at {field}")
    if isinstance(left, torch.Tensor):
        torch.testing.assert_close(left, right, rtol=0, atol=0, msg=f"Drift at {field}")
    elif isinstance(left, dict):
        check(left.keys() == right.keys(), f"Keys changed at {field}")
        for key in left:
            assert_same(left[key], right[key], f"{field}.{key}")
    elif isinstance(left, (tuple, list)):
        for index, (a, b) in enumerate(zip(left, right, strict=True)):
            assert_same(a, b, f"{field}[{index}]")
    else:
        check(left == right, f"Drift at {field}")


def verify_probe(root):
    left, right = root / "continuous", root / "split"
    spec = read(left / "protocol.json")
    check(
        spec["probe"] and spec["epochs"] == 2 and spec == read(right / "protocol.json"),
        "Not a paired probe",
    )
    for epoch in (1, 2):
        a, b = (verify_epoch(folder, epoch, spec) for folder in (left, right))
        for field in ("metrics", "best", "best_adapter", "best_hashes"):
            check(a[field] == b[field], f"Probe diverged at {field}")
        for folder, report in ((left, a), (right, b)):
            if epoch == 2:
                check(report == read(folder / "complete.json"), "Incomplete probe")
        rows = [predictions(folder / f"valid-{epoch:02d}.jsonl.gz") for folder in (left, right)]
        count = 0
        for first, second in zip(*rows, strict=True):
            check(first == second, "Restart changed the top 100 or raw scores")
            count += 1
        check(count == spec["expected"][0], "Incomplete probe rankings")
        for rank in range(spec["world"]):
            x, y = load_state(left, epoch, rank), load_state(right, epoch, rank)
            assert_same(x, y)
            if rank:
                replica = load_state(left, epoch, 0)
                for field in ("weights", "optimizer", "scheduler"):
                    assert_same(x[field], replica[field], field)
            check(x["steps"] == epoch * spec["updates"], "No resumed updates")
            if epoch == 2:
                earlier = load_state(right, 1, rank)["weights"]
                check(
                    any(not torch.equal(w, earlier[k]) for k, w in x["weights"].items()),
                    "No weight change",
                )
    return dict(
        verified=now(),
        protocol=spec,
        resume_exact=True,
        split_step=spec["updates"],
        final_step=2 * spec["updates"],
        replicas_verified=spec["world"],
        weights_updated=True,
    )
