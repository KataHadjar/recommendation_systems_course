import numpy as np
from scipy.sparse import csr_matrix


class SLIM:
    def __init__(self, l1=0.1, l2=1.0, max_features=30, iterations=30):
        self.l1, self.l2 = float(l1), float(l2)
        self.max_features, self.iterations = int(max_features), int(iterations)

    def fit(self, X):
        X = csr_matrix(X, dtype=np.float64)
        X.data[:] = 1.0
        co = (X.T @ X).tocsc()
        n_items = X.shape[1]
        rows, cols, values = [], [], []
        for target in range(n_items):
            a, b = co.indptr[target:target + 2]
            ids, cov = co.indices[a:b], co.data[a:b]
            keep = ids != target
            ids, cov = ids[keep], cov[keep]
            if not len(ids):
                continue
            if len(ids) > self.max_features:
                top = np.argpartition(cov, -self.max_features)[-self.max_features:]
                ids, cov = ids[top], cov[top]
            gram = co[ids, :][:, ids].toarray()
            diag = np.diag(gram).copy()
            gram.flat[::len(ids) + 1] += self.l2
            beta = np.zeros(len(ids), dtype=np.float64)
            for _ in range(self.iterations):
                for q in range(len(ids)):
                    d = diag[q] + self.l2
                    rho = cov[q] - gram[q] @ beta + d * beta[q]
                    beta[q] = max(0.0, (rho - self.l1) / d)
            nz = beta > 1e-10
            rows.extend(ids[nz]); cols.extend([target] * int(nz.sum())); values.extend(beta[nz])
        self.B = csr_matrix((values, (rows, cols)), shape=(n_items, n_items))
        self.X = X
        return self

    def score(self, user):
        return np.asarray((self.X.getrow(user) @ self.B).toarray()).ravel()
