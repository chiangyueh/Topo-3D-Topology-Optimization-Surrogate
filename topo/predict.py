import numpy as np
import torch

from .features import g, features
from .model import UNet3D, predict
from .scenarios import build
from .simp import optimize


def load_model(path):
    model = UNet3D()
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.eval()


def solid(x, vol):

    x = np.ravel(x)
    return (x > np.quantile(x, 1 - vol)).astype(float)


def compliance(x, F, fixed):

    return float(F @ g.solve(1e-9 + x * (1 - 1e-9), F, fixed))


def collapsed(p, F, fixed, vol):

    soft = np.clip(np.ravel(p) * vol / p.mean(), 0, 1) ** 3
    return compliance(solid(p, vol), F, fixed) / compliance(soft, F, fixed) > 2


def repair(p, F, fixed, vol):

    return optimize(g, F, fixed, vol, max_iter=3, min_iter=3, x0=p)[0].reshape(p.shape)


def design(model, spec):

    p = predict(model, torch.from_numpy(features(g, spec)[None]))[0].numpy()
    F, fixed = build(g, spec)
    if collapsed(p, F, fixed, spec["vol"]):
        p = repair(p, F, fixed, spec["vol"])
    return solid(p, spec["vol"]).reshape(p.shape)
