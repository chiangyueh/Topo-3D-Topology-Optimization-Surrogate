import numpy as np
from .fem import Grid

FACES = ['x0', 'x1', 'y0', 'y1', 'z0', 'z1']


def _face_nodes(g: Grid, face, c0, c1):

    axis, side = face[0], int(face[1])
    a0, a1 = range(c0[0], c1[0] + 1), range(c0[1], c1[1] + 1)
    out = []
    for u in a0:
        for v in a1:
            if axis == 'x':
                out.append(g.node(side * g.nelx, u, v))
            elif axis == 'y':
                out.append(g.node(u, side * g.nely, v))
            else:
                out.append(g.node(u, v, side * g.nelz))
    return out


def _face_dims(g: Grid, face):
    return {'x': (g.nely, g.nelz), 'y': (g.nelx, g.nelz), 'z': (g.nelx, g.nely)}[face[0]]


def random_scenario(g: Grid, rng: np.random.Generator):

    spec = {'supports': [], 'loads': [], 'vol': float(rng.uniform(0.08, 0.25))}
    sup_faces = list(rng.choice(FACES, size=rng.integers(1, 3), replace=False))
    for f in sup_faces:
        du, dv = _face_dims(g, f)
        if rng.random() < 0.35:
            c0, c1 = (0, 0), (du, dv)
        else:
            w, h = rng.integers(max(2, du // 5), du // 2 + 1), rng.integers(max(2, dv // 5), dv // 2 + 1)
            u0, v0 = rng.integers(0, du - w + 1), rng.integers(0, dv - h + 1)
            c0, c1 = (int(u0), int(v0)), (int(u0 + w), int(v0 + h))
        spec['supports'].append({'face': f, 'c0': list(map(int, c0)), 'c1': list(map(int, c1))})
    load_faces = [f for f in FACES if f not in sup_faces]
    for _ in range(int(rng.integers(1, 4))):
        f = str(rng.choice(load_faces))
        du, dv = _face_dims(g, f)
        u, v = int(rng.integers(0, du + 1)), int(rng.integers(0, dv + 1))
        d = rng.normal(size=3)
        if rng.random() < 0.5:
            d = np.array([0.0, -1.0, 0.0]) + 0.3 * d
        d /= np.linalg.norm(d)
        line = bool(rng.random() < 0.3)
        spec['loads'].append({'face': f, 'uv': [u, v], 'dir': [float(t) for t in d],
                              'mag': float(rng.uniform(0.5, 1.0)), 'line': line})
    return spec


def _patch(g, face, rng, size_range, center=None):

    du, dv = _face_dims(g, face)
    w = int(rng.integers(size_range[0], min(size_range[1], du) + 1))
    h = int(rng.integers(size_range[0], min(size_range[1], dv) + 1))
    if center is None:
        u0, v0 = int(rng.integers(0, du - w + 1)), int(rng.integers(0, dv - h + 1))
    else:
        u0 = int(np.clip(center[0] - w // 2, 0, du - w)); v0 = int(np.clip(center[1] - h // 2, 0, dv - h))
    return {'face': face, 'c0': [u0, v0], 'c1': [u0 + w, v0 + h]}


def _load(face, u, v, d, rng, line=False):
    d = np.asarray(d, float) + rng.normal(scale=0.25, size=3)
    d /= np.linalg.norm(d)
    return {'face': face, 'uv': [int(u), int(v)], 'dir': [float(t) for t in d],
            'mag': float(rng.uniform(0.5, 1.0)), 'line': bool(line)}


DOWN, SIDE = (0, -1, 0), [(1, 0, 0), (-1, 0, 0), (0, 0, 1), (0, 0, -1)]


def _wall(g, rng):

    if rng.random() < 0.5:
        sup = [_patch(g, 'x0', rng, (6, 21))]
    else:
        sup = [_patch(g, 'x0', rng, (3, 6), (int(rng.integers(3, 18)), int(rng.integers(3, 18)))) for _ in range(2)]
    loads = []
    for _ in range(int(rng.integers(1, 3))):
        f = str(rng.choice(['x1', 'y1', 'y0', 'z0', 'z1']))
        du, dv = _face_dims(g, f)
        u = int(rng.integers(du // 2, du + 1)) if f[0] in 'yz' else int(rng.integers(0, du + 1))
        v = int(rng.integers(0, dv + 1))
        d = DOWN if rng.random() < 0.75 else SIDE[int(rng.integers(4))]
        loads.append(_load(f, u, v, d, rng, line=rng.random() < 0.2))
    return sup, loads


def _floor(g, rng):

    sup = [_patch(g, 'y0', rng, (3, 10)) for _ in range(int(rng.integers(1, 4)))]
    loads = []
    for _ in range(int(rng.integers(1, 3))):
        du, dv = _face_dims(g, 'y1')
        d = DOWN if rng.random() < 0.75 else SIDE[int(rng.integers(4))]
        loads.append(_load('y1', rng.integers(0, du + 1), rng.integers(0, dv + 1), d, rng, line=rng.random() < 0.25))
    return sup, loads


def _ceiling(g, rng):

    sup = [_patch(g, 'y1', rng, (3, 12)) for _ in range(int(rng.integers(1, 3)))]
    du, dv = _face_dims(g, 'y0')
    loads = [_load('y0', rng.integers(0, du + 1), rng.integers(0, dv + 1), DOWN, rng, line=rng.random() < 0.2)
             for _ in range(int(rng.integers(1, 3)))]
    return sup, loads


def _span(g, rng):

    if rng.random() < 0.5:
        sup = [_patch(g, 'x0', rng, (4, 21)), _patch(g, 'x1', rng, (4, 21))]
    else:
        sup = [_patch(g, 'y0', rng, (3, 6), (int(rng.integers(0, 6)), int(rng.integers(3, 18)))),
               _patch(g, 'y0', rng, (3, 6), (int(rng.integers(34, 41)), int(rng.integers(3, 18))))]
    du, dv = _face_dims(g, 'y1')
    loads = [_load('y1', rng.integers(8, du - 7), rng.integers(0, dv + 1), DOWN, rng, line=rng.random() < 0.4)
             for _ in range(int(rng.integers(1, 3)))]
    return sup, loads


TEMPLATES = {'wall': (_wall, 0.25), 'floor': (_floor, 0.20), 'ceiling': (_ceiling, 0.10), 'span': (_span, 0.15)}
RANDOM_SHARE = 0.30


def mixed_scenario(g: Grid, rng: np.random.Generator):

    names = list(TEMPLATES) + ['random']
    p = [w for _, w in TEMPLATES.values()] + [RANDOM_SHARE]
    kind = str(rng.choice(names, p=np.array(p) / sum(p)))
    if kind == 'random':
        spec = random_scenario(g, rng)
    else:
        sup, loads = TEMPLATES[kind][0](g, rng)
        spec = {'supports': sup, 'loads': loads, 'vol': float(rng.uniform(0.08, 0.25))}
    spec['kind'] = kind
    return spec


def build(g: Grid, spec):

    fixed = []
    for s in spec['supports']:
        for n in _face_nodes(g, s['face'], s['c0'], s['c1']):
            fixed += [3 * n, 3 * n + 1, 3 * n + 2]
    fixed = np.unique(fixed)
    F = np.zeros(g.ndof)
    for L in spec['loads']:
        du, dv = _face_dims(g, L['face'])
        u, v = L['uv']
        nodes = _face_nodes(g, L['face'], (0, v), (du, v)) if L['line'] else _face_nodes(g, L['face'], (u, v), (u, v))
        for n in nodes:
            for a in range(3):
                F[3 * n + a] += L['mag'] * L['dir'][a] / len(nodes)
    F[fixed] = 0
    return F, fixed


MIN_GAP = 6


def load_support_gap(g: Grid, F, fixed):

    def xyz(n):
        return np.stack([n % g.nx, (n // g.nx) % g.ny, n // (g.nx * g.ny)], -1)
    ln = np.unique(np.nonzero(F)[0] // 3)
    if len(ln) == 0:
        return 0.0
    a, b = xyz(ln).astype(float), xyz(np.unique(fixed // 3)).astype(float)
    return float(np.sqrt(((a[:, None] - b[None]) ** 2).sum(-1)).min())


def sample(g: Grid, seed, i):

    attempt = 0
    while True:
        spec = mixed_scenario(g, np.random.default_rng([seed, i, attempt]))
        F, fixed = build(g, spec)
        if load_support_gap(g, F, fixed) >= MIN_GAP:
            return spec, F, fixed
        attempt += 1
