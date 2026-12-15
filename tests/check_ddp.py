"""Exercise the two-rank training path in fresh CPU processes with an uneven last batch."""

import os
import tempfile
from pathlib import Path

import torch.distributed as dist
import torch.multiprocessing as mp

from examples.tiny_qwen import toy_run
from fnscrs_extensions.checkpoint import verify_probe


def worker(rank, path, store, start, stop):
    dist.init_process_group("gloo", rank=rank, world_size=2, init_method=store.as_uri())
    try:
        toy_run(path, start, stop, world=2)
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    # PEFT serializes target_modules from a set. Use the pinned cluster seed in each child.
    os.environ["PYTHONHASHSEED"] = "42"
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for mode, start, stop in (("continuous", 0, 2), ("split", 0, 1), ("split", 1, 2)):
            mp.spawn(worker, (root / mode, root / f"{mode}-{start}.store", start, stop), nprocs=2)
        print(verify_probe(root))
