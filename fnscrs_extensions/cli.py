"""Explicit stages for a local, offline FNSCRS experiment."""

import argparse
import json
import os
from pathlib import Path

from .protocol import ARMS, CONFIG, write_new


def parser():
    cli = argparse.ArgumentParser(
        prog="python -m fnscrs_extensions", description=__doc__, allow_abbrev=False
    )
    actions = cli.add_subparsers(dest="command", required=True)
    commands = {}
    for command, description in (
        ("audit", "Check training and validation data without opening test files"),
        ("train", "Run an E probe or a B–E fine-tuning segment"),
        ("verify-probe", "Compare uninterrupted and resumed probes"),
        ("freeze", "Replay four sets of five validation epochs and lock B–F"),
        ("test", "Evaluate the locked adapters once on the separate test file"),
    ):
        cmd = actions.add_parser(
            command, help=description, description=description, allow_abbrev=False
        )
        commands[command] = cmd
        if command != "verify-probe":
            cmd.add_argument("name", choices=CONFIG)
            cmd.add_argument(
                "--data", type=Path, required=True, help="Isolated training/validation folder"
            )
        if command != "audit":
            cmd.add_argument(
                "--work", type=Path, required=True, help="One work folder per dataset and run"
            )
        if command in ("train", "test"):
            cmd.add_argument("--model", type=Path, required=True, help="Local Qwen snapshot")

    train = commands["train"]
    train.add_argument("--arm", required=True, choices=tuple(ARMS))
    train.add_argument("--adapter", required=True, type=Path, help="Initial augmented PEFT adapter")
    train.add_argument("--probe", choices=("continuous", "split"), help="Use the small E probe")
    train.add_argument(
        "--from-epoch", dest="start", type=int, default=0, help="Number of committed epochs"
    )
    train.add_argument(
        "--until-epoch", dest="stop", type=int, help="Stop after this epoch (inclusive)"
    )
    commands["test"].add_argument("--test-file", required=True, type=Path)
    return cli


def main(argv=None):
    args = parser().parse_args(argv)
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    if args.command == "train":
        from .training import train

        train(args)
        return
    if args.command == "verify-probe":
        from .checkpoint import verify_probe

        root = args.work / "probe"
        result = verify_probe(root)
        write_new(root / "verified.json", result)
    else:
        from .data import describe, load_corpus
        from .evaluation import freeze, test_once

        corpus = load_corpus(args.name, args.data)
        if args.command == "audit":
            result = describe(corpus)
        elif args.command == "freeze":
            lock = freeze(args.work, args.name, corpus)
            result = dict(
                epochs={arm: row["epoch"] for arm, row in lock["selected"].items()},
                strength=lock["F"]["strength"],
                path=str(args.work / "LOCK.json"),
            )
        else:
            report = test_once(args.work, args.name, corpus, args.model, args.test_file)
            result = dict(metrics=report["metrics"], contrasts=report["paired_contrasts"])
    print(json.dumps(result, indent=2, allow_nan=False))
