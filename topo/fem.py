import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

CORNERS = [(0, 0, 0), (1, 0, 0), (1, 1, 0), (0, 1, 0), (0, 0, 1), (1, 0, 1), (1, 1, 1), (0, 1, 1)]


def hex_ke(nu=0.3):

    lam, mu = nu / ((1 + nu) * (1 - 2 * nu)), 1 / (2 * (1 + nu))
    D = np.zeros((6, 6))
    D[:3, :3] = lam
    D[np.arange(3), np.arange(3)] += 2 * mu
    D[3, 3] = D[4, 4] = D[5, 5] = mu
    loc = np.array(CORNERS, float) * 2 - 1
    g = 1 / np.sqrt(3)
    KE = np.zeros((24, 24))
    for xi in (-g, g):
        for et in (-g, g):
            for ze in (-g, g):
                dN = np.stack([loc[:, 0] * (1 + et * loc[:, 1]) * (1 + ze * loc[:, 2]),
                               loc[:, 1] * (1 + xi * loc[:, 0]) * (1 + ze * loc[:, 2]),
                               loc[:, 2] * (1 + xi * loc[:, 0]) * (1 + et * loc[:, 1])], 1) / 4
                B = np.zeros((6, 24))
                for a in range(8):
                    bx, by, bz = dN[a]
                    B[0, 3 * a], B[1, 3 * a + 1], B[2, 3 * a + 2] = bx, by, bz
                    B[3, 3 * a], B[3, 3 * a + 1] = by, bx
                    B[4, 3 * a + 1], B[4, 3 * a + 2] = bz, by
                    B[5, 3 * a], B[5, 3 * a + 2] = bz, bx
                KE += B.T @ D @ B / 8
    return KE


class Grid:


    def __init__(self, nelx, nely, nelz):
        self.nelx, self.nely, self.nelz = nelx, nely, nelz
        self.nx, self.ny, self.nz = nelx + 1, nely + 1, nelz + 1
        self.ne = nelx * nely * nelz
        self.ndof = 3 * self.nx * self.ny * self.nz
        I, J, K = np.meshgrid(np.arange(nelx), np.arange(nely), np.arange(nelz), indexing='ij')
        self.I, self.J, self.K = I.ravel(), J.ravel(), K.ravel()
        en = np.stack([self.node(self.I + a, self.J + b, self.K + c) for a, b, c in CORNERS], 1)
        self.edof = np.repeat(en * 3, 3, 1) + np.tile([0, 1, 2], 8)
        self.iK = np.repeat(self.edof, 24, 1).ravel()
        self.jK = np.tile(self.edof, (1, 24)).ravel()
        self.KE = hex_ke()
        self.rbm = self._rigid_body_modes()

    def _rigid_body_modes(self):

        n = np.arange(self.nx * self.ny * self.nz)
        X = np.stack([n % self.nx, (n // self.nx) % self.ny, n // (self.nx * self.ny)], 1).astype(float)
        X -= X.mean(0)
        B = np.zeros((self.ndof, 6))
        for a in range(3):
            B[a::3, a] = 1
        B[1::3, 3], B[2::3, 3] = -X[:, 2], X[:, 1]
        B[0::3, 4], B[2::3, 4] = X[:, 2], -X[:, 0]
        B[0::3, 5], B[1::3, 5] = -X[:, 1], X[:, 0]
        return B

    def node(self, i, j, k):
        return i + self.nx * (j + self.ny * k)

    def solve_uniform(self, modulus, F, fixed):
        K = sp.csr_matrix((np.tile(self.KE.ravel() * modulus, self.ne), (self.iK, self.jK)),
                          shape=(self.ndof, self.ndof))
        free = np.setdiff1d(np.arange(self.ndof), fixed)
        U = np.zeros(self.ndof)
        U[free] = spla.spsolve(K[free][:, free].tocsc(), F[free])
        if not np.isfinite(U).all():
            raise ValueError('Non-finite displacement')
        return U

    def solve(self, Ee, F, fixed, U0=None, rtol=1e-6):

        K = sp.csr_matrix(((self.KE.ravel()[None, :] * Ee[:, None]).ravel(), (self.iK, self.jK)),
                          shape=(self.ndof, self.ndof))
        free = np.setdiff1d(np.arange(self.ndof), fixed)
        Kf = K[free][:, free].tocsr()
        U = np.zeros(self.ndof) if U0 is None else U0.copy()
        import pyamg
        M = pyamg.smoothed_aggregation_solver(Kf, B=self.rbm[free], max_coarse=500).aspreconditioner()
        u, _ = spla.cg(Kf, F[free], x0=U[free], rtol=rtol, maxiter=500, M=M)
        U[free] = u
        U[fixed] = 0
        return U
