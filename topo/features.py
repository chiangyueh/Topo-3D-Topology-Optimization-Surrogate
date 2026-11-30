import numpy as np
from scipy import ndimage
from .fem import Grid, CORNERS
from .scenarios import build
from .simp import optimize

SIZE = (40, 20, 20)
g = Grid(*SIZE)
_gc = Grid(20, 10, 10)


def _to_elem(g: Grid, nodal):

    a = nodal.reshape(g.nz, g.ny, g.nx, -1).transpose(2, 1, 0, 3)
    X, Y, Z = g.nelx, g.nely, g.nelz
    return sum(a[i:i + X, j:j + Y, k:k + Z] for i, j, k in CORNERS) / 8.0


def _up(a):

    return a.repeat(2, -3).repeat(2, -2).repeat(2, -1)


def boundary(g: Grid, spec):

    F, fixed = build(g, spec)
    nn = g.nx * g.ny * g.nz
    sup = np.zeros((nn, 1)); sup[np.unique(fixed // 3), 0] = 1
    f = _to_elem(g, F.reshape(nn, 3))
    fmag = np.linalg.norm(f, axis=-1)
    f = f / fmag.max()
    s = _to_elem(g, sup)[..., 0] > 0
    l = fmag > 1e-12 * fmag.max()
    ds = ndimage.distance_transform_edt(~s) / SIZE[0]
    dl = ndimage.distance_transform_edt(~l) / SIZE[0]
    return np.stack([s, f[..., 0], f[..., 1], f[..., 2], l, ds, dl, np.full(SIZE, spec['vol'])]).astype(np.float32)


def coarse_problem(g: Grid, spec):

    F, fixed = build(g, spec)
    n = np.arange(g.nx * g.ny * g.nz)
    cn = _gc.node((n % g.nx) // 2, ((n // g.nx) % g.ny) // 2, (n // (g.nx * g.ny)) // 2)
    Fc = np.zeros(_gc.ndof)
    for a in range(3):
        np.add.at(Fc, 3 * cn + a, F[3 * n + a])
    fn = np.unique(cn[np.unique(fixed // 3)])
    return Fc, np.concatenate([3 * fn, 3 * fn + 1, 3 * fn + 2])


def physics(g: Grid, spec):

    Fc, fixc = coarse_problem(g, spec)
    U = _gc.solve_uniform(spec['vol'] ** 3, Fc, fixc)
    ue = U[_gc.edof]
    ce = np.einsum('ij,jk,ik->i', ue, _gc.KE, ue).reshape(_gc.nelx, _gc.nely, _gc.nelz)
    en = np.clip(np.log10(np.maximum(ce, 1e-30) / ce.max()), -6, 0) / 6 + 1
    u = _to_elem(_gc, U.reshape(-1, 3))
    u = u / np.linalg.norm(u, axis=-1).max()
    return _up(np.concatenate([en[None], u.transpose(3, 0, 1, 2)])).astype(np.float32)


def coarse_simp(g: Grid, spec):

    Fc, fixc = coarse_problem(g, spec)
    x, _, _ = optimize(_gc, Fc, fixc, spec['vol'], rmin=1.2, max_iter=15, min_iter=15)
    return _up(x.reshape(1, 20, 10, 10)).astype(np.float32)


def features(g: Grid, spec, coarse=None):

    c = coarse_simp(g, spec) if coarse is None else coarse[None]
    return np.concatenate([boundary(g, spec), physics(g, spec), c])
