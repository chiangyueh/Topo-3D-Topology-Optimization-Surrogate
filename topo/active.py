import glob
import json
import os
import time
from multiprocessing import Pool

import torch

from .features import g, features
from .model import predict_all
from .predict import load_model, collapsed
from .scenarios import sample, build

_model = None


def _init(model_path):
    global _model
    torch.set_num_threads(1)
    _model = load_model(model_path)


def _score_one(args):
    data_dir, seed, i = args
    spec = sample(g, seed, i)[0]
    P = predict_all(_model, torch.from_numpy(features(g, spec)[None]))[:, 0]
    p = P.mean(0).numpy()
    dis = float((P - P.mean(0)).abs().mean() / P.mean())
    F, fixed = build(g, spec)
    collapse = collapsed(p, F, fixed, spec["vol"])
    r = {"id": i, "kind": spec["kind"], "disagreement": dis, "collapse": collapse, "score": dis + collapse}
    json.dump(r, open(f"{data_dir}/scores/h_{i:06d}.json", "w"))


def select(cfg, model_path, ids, workers, max_seconds):
    d = cfg["data"]["dir"]
    os.makedirs(f"{d}/scores", exist_ok=True)
    todo = [(d, cfg["seed"], i) for i in ids if not os.path.exists(f"{d}/scores/h_{i:06d}.json")]
    print(f"{len(todo)} to score", flush=True)
    t0, n = time.time(), 0
    with Pool(workers, initializer=_init, initargs=(model_path,)) as p:
        for n, _ in enumerate(p.imap_unordered(_score_one, todo), 1):
            if n % 20 == 0:
                print(f"{n}/{len(todo)}", flush=True)
            if time.time() - t0 > max_seconds:
                break
    print("done" if n == len(todo) else "paused, run again", flush=True)
    rows = sorted((json.load(open(f)) for f in glob.glob(f"{d}/scores/h_*.json")), key=lambda r: -r["score"])
    pick = cfg["active"]["pick"]
    open(f"{d}/hard_ids.txt", "w").write("".join(f"{r['id']}\n" for r in sorted(rows[:pick], key=lambda r: r["id"])))
    print(f"{len(rows)} scored, {sum(r['collapse'] for r in rows)} collapse; top {min(pick, len(rows))} -> {d}/hard_ids.txt")
