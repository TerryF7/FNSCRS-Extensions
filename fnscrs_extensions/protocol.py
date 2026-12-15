"""Seed-42 settings, input fingerprints and write-once receipts."""

import hashlib
import json
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
INPUTS = json.loads((HERE / "inputs.json").read_bytes())
ARMS = "BCDE"
SEED = 42
EPOCHS = 5
BATCH = 16
STRENGTHS = (0.0, 0.10, 0.25, 0.50)
CONFIG = {
    "redial": dict(length=160, lr=2e-4, train=29810, valid=(2716, 3318), test=(3341, 4036)),
    "inspired": dict(length=240, lr=1e-4, train=1404, valid=(200, 164), test=(174, 161)),
}


def now():
    return datetime.now().astimezone().isoformat(timespec="seconds")


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(2**20), b""):
            h.update(chunk)
    return h.hexdigest()


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def read(path):
    return json.loads(path.read_bytes())


def write_new(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf-8") as out:
        json.dump(value, out, ensure_ascii=False, indent=2, allow_nan=False)
        out.write("\n")


def verified(path, expected):
    check(digest(path) == expected, f"Changed input: {path}")
    return path


def adapter_hashes(directory):
    return {
        name: digest(directory / name)
        for name in ("adapter_config.json", "adapter_model.safetensors")
    }


def objective(report):
    # Compare integer hit counts on identical target sets, then target-mean NDCG.
    return report["hits@10"], report["ndcg@10"]


def select_epoch(reports):
    check(len(reports) == EPOCHS, "Missing validation epoch")
    check([r["epoch"] for r in reports] == list(range(1, EPOCHS + 1)), "Invalid epoch order")
    check(len({r["metrics"]["count"] for r in reports}) == 1, "Inconsistent denominator")
    return max(reports, key=lambda r: objective(r["metrics"]))


def package_hash():
    """Fingerprint the implementation and pinned inputs independent of install path."""
    state = hashlib.sha256()
    for path in sorted([*HERE.glob("*.py"), HERE / "inputs.json"]):
        state.update(f"{path.name} {digest(path)}\n".encode())
    return state.hexdigest()


def verify_model(folder):
    """Check the public snapshot before loading any weights from local disk."""
    for name, expected in INPUTS["model"]["files"].items():
        path = folder / name
        size = path.stat().st_size
        check(size == expected["bytes"], f"Wrong file size for {name}")
        if "sha256" in expected:
            verified(path, expected["sha256"])
        else:
            header = f"blob {size}\0".encode()
            actual = hashlib.sha1(header + path.read_bytes(), usedforsecurity=False).hexdigest()
            check(actual == expected["git_blob_sha1"], f"Wrong Git blob for {name}")
    check(not (folder / "model.safetensors").exists(), "Unexpected unsharded weights")
    check(not (folder / "adapter_config.json").exists(), "Base directory contains an adapter")
