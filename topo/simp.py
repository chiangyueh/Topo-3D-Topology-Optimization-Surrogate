import numpy as np
import scipy.sparse as sp
from .fem import Grid

EMIN, PENAL, MOVE = 1e-9, 3.0, 0.2


def density_filter(g: Grid, rmin):
    R = int(np.ceil(rmin)) - 1
    rows, cols, vals = [], [], []
    e = np.arange(g.ne)
    for di in range(-R, R + 1):
        for dj in range(-R, R + 1):
            for dk in range(-R, R + 1):
                w = rmin - np.sqrt(di * di + dj * dj + dk * dk)
                if w <= 0:
                    continue
                i2, j2, k2 = g.I + di, g.J + dj, g.K + dk
                ok = (i2 >= 0) & (i2 < g.nelx) & (j2 >= 0) & (j2 < g.nely) & (k2 >= 0) & (k2 < g.nelz)
                rows.append(e[ok])
                cols.append(((i2 * g.nely + j2) * g.nelz + k2)[ok])
                vals.append(np.full(ok.sum(), w))
    H = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(g.ne, g.ne))
    return H, np.asarray(H.sum(1)).ravel()


def optimize(g: Grid, F, fixed, vol, rmin=1.5, max_iter=100, min_iter=40, x0=None):


    H, Hs = density_filter(g, rmin)
    x = np.full(g.ne, vol) if x0 is None else np.clip(np.ravel(x0), 1e-3, 1.0)
    xp, target, dv = x.copy(), vol * g.ne, H @ (np.ones(g.ne) / Hs)
    U, hist = None, []
    for it in range(1, max_iter + 1):
        Ee = EMIN + xp ** PENAL * (1 - EMIN)
        U = g.solve(Ee, F, fixed, U)
        ue = U[g.edof]
        ce = np.einsum('ij,jk,ik->i', ue, g.KE, ue)
        hist.append(float((Ee * ce).sum()))
        dc = H @ (-PENAL * xp ** (PENAL - 1) * (1 - EMIN) * ce / Hs)
        l1, l2 = 0.0, 1e9
        while (l2 - l1) / (l1 + l2) > 1e-4:
            lm = 0.5 * (l1 + l2)
            xn = np.clip(x * np.sqrt(np.maximum(-dc, 0) / dv / lm), np.maximum(0, x - MOVE), np.minimum(1, x + MOVE))
            xp = (H @ xn) / Hs
            l1, l2 = (lm, l2) if xp.sum() > target else (l1, lm)
        x = xn
        if it >= min_iter and len(hist) > 5 and abs(hist[-1] - hist[-6]) / hist[-1] < 1e-3:
            break
    return xp, hist[-1], it
