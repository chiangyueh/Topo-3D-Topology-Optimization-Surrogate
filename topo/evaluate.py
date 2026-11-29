import json
from multiprocessing import Pool

import numpy as np
import torch

from .data import load_dataset
from .features import g
from .model import predict
from .predict import load_model, solid, compliance, collapsed, repair
from .scenarios import build


def _check_one(job):
    i, spec, p, y, c = job
    F, fixed = build(g, spec)
    v = spec["vol"]
    ref = compliance(solid(y, v), F, fixed)
    r = {"id": i, "kind": spec["kind"], "stiffness": compliance(solid(p, v), F, fixed) / ref,
         "coarse": compliance(solid(c, v), F, fixed) / ref, "repaired": collapsed(p, F, fixed, v)}
    r["final"] = compliance(solid(repair(p, F, fixed, v) if r["repaired"] else p, v), F, fixed) / ref
    return r


def _stats(rows, key):
    s = np.array([r[key] for r in rows])
    return {"median": float(np.median(s)), "within_10pct": float((s <= 1.1).mean()),
            "within_25pct": float((s <= 1.25).mean()), "over_2x": float((s > 2).mean())}


def evaluate(cfg, model_path, n, out, workers):
    X, Y, meta, split = load_dataset(cfg)
    te = split["test"]
    te = te[np.linspace(0, len(te) - 1, min(n, len(te))).astype(int)]
    model = load_model(model_path)
    jobs = []
    for k in te:
        i = meta["ids"][k]
        spec = meta["spec"][k]
        x = torch.from_numpy(X[k:k + 1].astype(np.float32))
        jobs.append((i, spec, predict(model, x)[0].numpy(), Y[k] / 255.0, x[0, 12].numpy()))
    rows = []
    with Pool(workers) as p:
        for r in p.imap(_check_one, jobs):
            rows.append(r)
            print(f"#{r['id']:5d} {r['kind']:8s} stiffness {r['stiffness']:8.3g}  coarse {r['coarse']:8.3g}  "
                  f"final {r['final']:.3f}{'  (repaired)' if r['repaired'] else ''}", flush=True)
    summary = {"n": len(rows), "model": _stats(rows, "stiffness"), "coarse_only": _stats(rows, "coarse"),
               "final": _stats(rows, "final"), "repaired": int(sum(r["repaired"] for r in rows))}
    json.dump({"summary": summary, "rows": rows}, open(out, "w"), indent=1)
    print(json.dumps(summary, indent=1))
