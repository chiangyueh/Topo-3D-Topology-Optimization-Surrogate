import json
import os
import time

import numpy as np
import torch
import torch.nn.functional as F

from .data import load_dataset
from .model import UNet3D, symmetry, predict

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def batch(X, Y, idx):
    idx = np.sort(idx)
    x = torch.from_numpy(X[idx].astype(np.float32)).to(DEVICE)
    y = torch.from_numpy(Y[idx].astype(np.float32) / 255)[:, None].to(DEVICE)
    return x, y


def iou(p, y, vol):

    a, b = p > np.quantile(p, 1 - vol), y > np.quantile(y, 1 - vol)
    return float((a & b).sum() / (a | b).sum())


@torch.no_grad()
def scores(model, X, Y, vol, idx, sym=False):
    idx, out = np.sort(idx), []
    for s in range(0, len(idx), 16):
        x, y = batch(X, Y, idx[s:s + 16])
        p = predict(model, x) if sym else torch.sigmoid(model(x))[:, 0]
        out += [iou(pi, yi, v) for pi, yi, v in zip(p.cpu().numpy(), y[:, 0].cpu().numpy(), vol[idx[s:s + 16]])]
    return out


def train(cfg, out):
    c = cfg["train"]
    torch.manual_seed(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    os.makedirs(out, exist_ok=True)
    X, Y, meta, split = load_dataset(cfg)
    ids, vol, kind = np.array(meta["ids"]), np.array(meta["vol"], np.float32), np.array(meta["kind"])
    tr, va, te = split["train"], split["val"], split["test"]
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError("Train, validation and test splits must be nonempty")
    if min(c["epochs"], c["batch"], c["eval_every"]) <= 0:
        raise ValueError("epochs, batch and eval_every must be positive")
    steps_per_epoch = (len(tr) + c["batch"] - 1) // c["batch"]
    total_steps = steps_per_epoch * c["epochs"]
    print(f"{DEVICE}: {len(tr)} train / {len(va)} val / {len(te)} test; {steps_per_epoch} steps/epoch, {total_steps} total", flush=True)

    model = UNet3D().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), c["lr"], weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, c["lr"], total_steps=total_steps, pct_start=0.1)
    best, log, start, t0 = -1.0, [], 1, time.time()
    signature = {"ids": ids.tolist(), "epochs": c["epochs"], "batch": c["batch"], "lr": c["lr"], "seed": cfg["seed"], "eval_every": c["eval_every"]}
    if os.path.exists(f"{out}/ckpt.pt"):
        ck = torch.load(f"{out}/ckpt.pt", map_location=DEVICE, weights_only=False)
        if ck.get("signature") != signature:
            raise ValueError("Checkpoint configuration or dataset changed; use a new --out directory")
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        best, log, start = ck["best"], ck["log"], ck["epoch"] + 1
        rng.bit_generator.state = ck["rng"]
        print(f"continuing from epoch {ck['epoch']}", flush=True)

    for epoch in range(start, c["epochs"] + 1):
        model.train()
        order = rng.permutation(tr)
        loss_sum = 0.0
        for offset in range(0, len(order), c["batch"]):
            idx = order[offset:offset + c["batch"]]
            x, y = symmetry(*batch(X, Y, idx), int(rng.integers(16)))
            logit = model(x)
            vol_err = (torch.sigmoid(logit).mean(dim=(1, 2, 3, 4)) - x[:, 7, 0, 0, 0]).abs().mean()
            loss = F.binary_cross_entropy_with_logits(logit, y) + vol_err
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
            loss_sum += loss.item() * len(idx)
        entry = {"epoch": epoch, "step": epoch * steps_per_epoch, "loss": loss_sum / len(tr), "sec": time.time() - t0}
        if epoch % c["eval_every"] == 0 or epoch == c["epochs"]:
            model.eval()
            v = float(np.mean(scores(model, X, Y, vol, va)))
            entry["val_iou"] = v
            if v > best:
                best = v
                torch.save({k: t.cpu() for k, t in model.state_dict().items()}, f"{out}/model.pt")
        log.append(entry)
        val_text = f"  val IoU {entry['val_iou']:.3f}" if "val_iou" in entry else ""
        print(f"epoch {epoch}/{c['epochs']}  loss {entry['loss']:.4f}{val_text}  {entry['sec']:.0f}s", flush=True)
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                    "epoch": epoch, "best": best, "log": log, "rng": rng.bit_generator.state,
                    "signature": signature}, f"{out}/ckpt.tmp")
        os.replace(f"{out}/ckpt.tmp", f"{out}/ckpt.pt")

    model.load_state_dict(torch.load(f"{out}/model.pt", map_location=DEVICE))
    s = scores(model, X, Y, vol, te, sym=True)
    rows = [{"id": int(ids[i]), "kind": str(kind[i]), "iou": v} for i, v in zip(np.sort(te), s)]
    by_kind = {k: float(np.mean([r["iou"] for r in rows if r["kind"] == k])) for k in sorted(set(kind[te]))}
    res = {"n_train": len(tr), "epochs": c["epochs"], "steps": total_steps, "test_iou": float(np.mean(s)), "test_iou_by_kind": by_kind,
           "log": log, "rows": rows}
    json.dump(res, open(f"{out}/result.json", "w"), indent=1)
    print(f"test IoU {res['test_iou']:.3f}  " + "  ".join(f"{k} {v:.3f}" for k, v in by_kind.items()))
