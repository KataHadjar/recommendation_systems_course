import numpy as np
import torch


class FactorizationMachine:
    def __init__(self, factors=24, learning_rate=0.01, reg=1e-5, epochs=8, seed=2026):
        self.factors, self.lr, self.reg = int(factors), float(learning_rate), float(reg)
        self.epochs, self.seed = int(epochs), int(seed)

    def fit(self, users, items, categories, ratings, n_users, n_items, n_categories):
        torch.manual_seed(self.seed)
        self.device = torch.device("cpu")
        self.n_users, self.n_items, self.n_categories = n_users, n_items, n_categories
        offsets = (0, n_users, n_users + n_items)
        x = np.column_stack([np.asarray(users) + offsets[0], np.asarray(items) + offsets[1],
                             np.asarray(categories) + offsets[2]])
        y = torch.tensor(ratings, dtype=torch.float32)
        xt = torch.tensor(x, dtype=torch.long)
        n_features = n_users + n_items + n_categories
        self.V = torch.nn.Parameter(torch.randn(n_features, self.factors) * 0.01)
        self.w = torch.nn.Parameter(torch.zeros(n_features))
        self.bias = torch.nn.Parameter(torch.tensor(float(np.mean(ratings))))
        optimizer = torch.optim.Adam([self.V, self.w, self.bias], lr=self.lr, weight_decay=self.reg)
        generator = torch.Generator().manual_seed(self.seed)
        for _ in range(self.epochs):
            order = torch.randperm(len(y), generator=generator)
            for ids in order.split(8192):
                feats = xt[ids]
                emb = self.V[feats]
                linear = self.w[feats].sum(dim=1)
                interaction = 0.5 * ((emb.sum(dim=1) ** 2) - (emb ** 2).sum(dim=1)).sum(dim=1)
                pred = self.bias + linear + interaction
                loss = torch.mean((pred - y[ids]) ** 2)
                optimizer.zero_grad(); loss.backward(); optimizer.step()
        return self

    def score(self, user, item_categories):
        items = torch.arange(self.n_items)
        cats = torch.tensor(item_categories, dtype=torch.long)
        u = torch.full((self.n_items,), int(user), dtype=torch.long)
        feats = torch.stack([u, items + self.n_users,
                             cats + self.n_users + self.n_items], dim=1)
        emb = self.V[feats]
        linear = self.w[feats].sum(dim=1)
        interaction = 0.5 * ((emb.sum(dim=1) ** 2) - (emb ** 2).sum(dim=1)).sum(dim=1)
        return (self.bias + linear + interaction).detach().numpy()
