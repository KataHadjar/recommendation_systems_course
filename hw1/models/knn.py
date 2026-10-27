import numpy as np
from scipy.sparse import csr_matrix
from sklearn.preprocessing import normalize


class ItemKNN:
    def __init__(self, k=80, shrink=10.0):
        self.k, self.shrink = int(k), float(shrink)

    def fit(self, X):
        X = csr_matrix(X, dtype=np.float64)
        self.X = X
        self.means = np.asarray(X.sum(axis=1)).ravel() / np.maximum(np.diff(X.indptr), 1)
        centered = X.copy()
        centered.data -= np.repeat(self.means, np.diff(centered.indptr))
        centered = normalize(centered, norm="l2", axis=0)

        sim = (centered.T @ centered).tocsc()
        counts = (X.T @ X).tocsc()

        shrink = counts.copy()
        shrink.data = shrink.data / (shrink.data + self.shrink)
        
        sim = sim.multiply(shrink).tocsc()
        sim.setdiag(0.0); sim.eliminate_zeros()
        for j in range(sim.shape[1]):
            a, b = sim.indptr[j:j + 2]
            if b - a > self.k:
                keep = np.argpartition(sim.data[a:b], -self.k)[-self.k:]
                drop = np.ones(b - a, dtype=bool); drop[keep] = False
                sim.data[a:b][drop] = 0.0
        sim.eliminate_zeros()
        self.sim = sim.tocsr()
        return self

    def score(self, user):
        hist = self.X.getrow(user)
        values = hist.data - self.means[user]
        n = self.X.shape[1]
        history = csr_matrix((values, (hist.indices, np.zeros(len(values), dtype=int))), shape=(n, 1))
        mask = csr_matrix((np.ones(len(values)), (hist.indices, np.zeros(len(values), dtype=int))), shape=(n, 1))
        numerator = (self.sim @ history).toarray().ravel()
        denominator = (abs(self.sim) @ mask).toarray().ravel() + 1e-9
        return self.means[user] + numerator / denominator
