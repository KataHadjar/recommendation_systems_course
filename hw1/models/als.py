import numpy as np
from scipy.sparse import csr_matrix


class ImplicitALS:
    def __init__(self, factors=32, regularization=0.1, alpha=20, iterations=12, seed=2026):
        self.factors, self.reg, self.alpha = int(factors), float(regularization), float(alpha)
        self.iterations, self.seed = int(iterations), int(seed)

    def fit(self, X):
        X = csr_matrix(X, dtype=np.float64)
        self.X = X
        rng = np.random.default_rng(self.seed)
        n_users, n_items = X.shape
        self.U = rng.normal(0, 0.05, (n_users, self.factors))
        self.V = rng.normal(0, 0.05, (n_items, self.factors))
        self.conf = X.copy(); self.conf.data = 1.0 + self.alpha * self.conf.data
        self._solve(self.U, self.V, self.conf, X, self.reg)
        self._solve(self.V, self.U, self.conf.T.tocsr(), X.T.tocsr(), self.reg)
        for _ in range(self.iterations - 1):
            self._solve(self.U, self.V, self.conf, X, self.reg)
            self._solve(self.V, self.U, self.conf.T.tocsr(), X.T.tocsr(), self.reg)
        return self

    @staticmethod
    def _solve(target, fixed, conf, pref, reg):
        gram = fixed.T @ fixed
        eye = np.eye(fixed.shape[1])
        for row in range(target.shape[0]):
            a, b = conf.indptr[row:row + 2]
            idx = conf.indices[a:b]
            c = conf.data[a:b]
            p = pref.data[pref.indptr[row]:pref.indptr[row + 1]]
            A = gram + (fixed[idx].T * (c - 1.0)) @ fixed[idx] + reg * eye
            target[row] = np.linalg.solve(A, fixed[idx].T @ (c * p))

    def score(self, user):
        return self.V @ self.U[user]
