import numpy as np
from scipy.sparse import csr_matrix


class TimeSVDpp:
    def __init__(self, factors=16, learning_rate=0.005, reg=0.02, epochs=5,
                 time_bins=30, seed=2026):
        self.factors = int(factors)
        self.lr, self.reg = float(learning_rate), float(reg)
        self.epochs, self.time_bins, self.seed = int(epochs), int(time_bins), int(seed)

    def fit(self, users, items, ratings, timestamps, n_users, n_items):
        u = np.asarray(users, dtype=np.int32); i = np.asarray(items, dtype=np.int32)
        r = np.asarray(ratings, dtype=np.float64)

        
        t = np.asarray(timestamps, dtype=np.float64) / (86400.0 * 365.25)
        self.n_users, self.n_items = int(n_users), int(n_items)
        self.t_min, self.t_max = float(t.min()), float(t.max())
        self.mu = float(r.mean())
        bins = np.floor((t - self.t_min) / max(self.t_max - self.t_min, 1.0) * self.time_bins)
        bins = np.clip(bins.astype(np.int32), 0, self.time_bins - 1)
        counts = np.bincount(u, minlength=n_users)
        user_mean_t = np.bincount(u, weights=t, minlength=n_users) / np.maximum(counts, 1)
        dev = np.sign(t - user_mean_t[u]) * np.abs(t - user_mean_t[u]) ** 0.4
        self.user_mean_t = user_mean_t
        history = csr_matrix((np.ones(len(u)), (u, i)), shape=(n_users, n_items))
        self.histories = [history.indices[history.indptr[x]:history.indptr[x + 1]].copy()
                          for x in range(n_users)]
        rng = np.random.default_rng(self.seed)
        self.p = rng.normal(0, 0.02, (n_users, self.factors))
        self.q = rng.normal(0, 0.02, (n_items, self.factors))
        self.y = rng.normal(0, 0.005, (n_items, self.factors))
        self.bu = np.zeros(n_users); self.bi = np.zeros(n_items)
        self.alpha = np.zeros(n_users); self.but = np.zeros((n_users, self.time_bins))
        norm = np.array([1.0 / np.sqrt(max(len(h), 1)) for h in self.histories])
        for _ in range(self.epochs):
            for z in rng.permutation(len(r)):
                user, item = int(u[z]), int(i[z]); h = self.histories[user]
                implicit = norm[user] * self.y[h].sum(axis=0) if len(h) else 0.0
                pu, qi = self.p[user].copy(), self.q[item].copy()
                factors = pu + implicit
                pred = (self.mu + self.bu[user] + self.bi[item] + self.but[user, bins[z]]
                        + self.alpha[user] * dev[z] + factors @ qi)
                err = r[z] - pred; lr = self.lr
                self.bu[user] += lr * (err - self.reg * self.bu[user])
                self.bi[item] += lr * (err - self.reg * self.bi[item])
                self.but[user, bins[z]] += lr * (err - self.reg * self.but[user, bins[z]])
                self.alpha[user] += lr * (err * dev[z] - self.reg * self.alpha[user])
                self.p[user] += lr * (err * qi - self.reg * pu)
                self.q[item] += lr * (err * factors - self.reg * qi)
                if len(h):
                    self.y[h] += lr * (err * norm[user] * qi - self.reg * self.y[h])
        return self

    def score(self, user, timestamp=None):
        t = self.t_max if timestamp is None else float(timestamp) / (86400.0 * 365.25)
        b = int(np.clip(np.floor((t - self.t_min) / max(self.t_max - self.t_min, 1.0)
                                * self.time_bins), 0, self.time_bins - 1))
        dev = np.sign(t - self.user_mean_t[user]) * abs(t - self.user_mean_t[user]) ** 0.4
        h = self.histories[user]
        implicit = self.y[h].sum(axis=0) / np.sqrt(max(len(h), 1)) if len(h) else 0.0
        user_vec = self.p[user] + implicit
        return (self.mu + self.bu[user] + self.bi + self.but[user, b] + self.alpha[user] * dev
                + self.q @ user_vec)
