import argparse
import os

os.environ.setdefault("OMP_NUM_THREADS", "1")

from .config import load_config


def parse_ids(s):

    if os.path.exists(s):
        return [int(l) for l in open(s) if l.strip()]
    lo, hi = map(int, s.split("-"))
    return list(range(lo, hi + 1))


def main(argv=None):
    parser = argparse.ArgumentParser(prog="topo")
    subparsers = parser.add_subparsers(dest="command", required=True)
    commands = {}
    for name in ["generate", "train", "evaluate", "select"]:
        commands[name] = subparsers.add_parser(name)
        commands[name].add_argument("--config", default="configs/topo.yaml")
        commands[name].add_argument("--set", nargs="*", default=[])
        commands[name].add_argument("--workers", type=int, default=os.cpu_count())
    for name in ["generate", "select"]:
        commands[name].add_argument("--max-seconds", type=float, default=1e9)

    commands["generate"].add_argument("--ids", required=True, help="0-9999 or data/hard_ids.txt")

    command = commands["train"]
    command.add_argument("--out", default="runs/base")

    command = commands["evaluate"]
    command.add_argument("--model", default="weights/topo.pt")
    command.add_argument("--n", type=int)
    command.add_argument("--out", default="runs/evaluation.json")

    command = commands["select"]
    command.add_argument("--model", default="weights/topo.pt")
    command.add_argument("--ids", help="candidates, default from config")

    args = parser.parse_args(argv)
    cfg = load_config(args.config, args.set)
    if args.command == "generate":
        from .data import generate
        generate(cfg, parse_ids(args.ids), args.workers, args.max_seconds)
    elif args.command == "train":
        from .train import train
        train(cfg, args.out)
    elif args.command == "evaluate":
        from .evaluate import evaluate
        os.makedirs(os.path.dirname(args.out), exist_ok=True)
        evaluate(cfg, args.model, args.n or cfg["evaluate"]["samples"], args.out, args.workers)
    elif args.command == "select":
        from .active import select
        select(cfg, args.model, parse_ids(args.ids or cfg["active"]["candidates"]), args.workers, args.max_seconds)
