"""A compact PyTorch implementation of LightGCN with BPR training."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
import torch
from torch import nn


class LightGCN(nn.Module):
    def __init__(self, n_users: int, n_items: int, dim: int = 64, n_layers: int = 3):
        super().__init__()
        self.n_users = n_users
        self.n_items = n_items
        self.n_layers = n_layers
        self.user_embedding = nn.Embedding(n_users, dim)
        self.item_embedding = nn.Embedding(n_items, dim)
        nn.init.normal_(self.user_embedding.weight, std=0.1)
        nn.init.normal_(self.item_embedding.weight, std=0.1)
        self.register_buffer("adjacency", torch.empty(0), persistent=False)

    def set_interactions(self, users: np.ndarray, items: np.ndarray, device: torch.device) -> None:
        """Create the symmetrically normalized user-item graph adjacency."""
        rows = np.concatenate([users, self.n_users + items]).astype(np.int64)
        cols = np.concatenate([self.n_users + items, users]).astype(np.int64)
        values = np.ones(rows.size, dtype=np.float32)
        graph = sp.coo_matrix((values, (rows, cols)), shape=(self.n_users + self.n_items,) * 2).tocsr()
        graph.data[:] = 1.0
        degree = np.asarray(graph.sum(axis=1)).ravel()
        inv_sqrt = np.zeros_like(degree, dtype=np.float32)
        nonzero = degree > 0
        inv_sqrt[nonzero] = degree[nonzero] ** -0.5
        normalized = sp.diags(inv_sqrt) @ graph @ sp.diags(inv_sqrt)
        coo = normalized.tocoo()
        indices = torch.tensor(np.vstack([coo.row, coo.col]), dtype=torch.long, device=device)
        vals = torch.tensor(coo.data, dtype=torch.float32, device=device)
        self.adjacency = torch.sparse_coo_tensor(indices, vals, coo.shape, device=device).coalesce()

    def propagate(self) -> tuple[torch.Tensor, torch.Tensor]:
        ego = torch.cat([self.user_embedding.weight, self.item_embedding.weight], dim=0)
        layers = [ego]
        x = ego
        for _ in range(self.n_layers):
            x = torch.sparse.mm(self.adjacency, x)
            layers.append(x)
        final = torch.stack(layers, dim=0).mean(dim=0)
        return final[:self.n_users], final[self.n_users:]

    def forward(self, users: torch.Tensor, positives: torch.Tensor, negatives: torch.Tensor):
        user_all, item_all = self.propagate()
        u = user_all[users]
        pos = item_all[positives]
        neg = item_all[negatives]
        pos_score = (u * pos).sum(dim=1)
        neg_score = (u * neg).sum(dim=1)
        reg = (
            self.user_embedding(users).pow(2).sum(dim=1)
            + self.item_embedding(positives).pow(2).sum(dim=1)
            + self.item_embedding(negatives).pow(2).sum(dim=1)
        ).mean()
        return pos_score, neg_score, reg


def fit_lightgcn(
    users: np.ndarray,
    items: np.ndarray,
    n_users: int,
    n_items: int,
    *,
    dim: int = 64,
    n_layers: int = 3,
    epochs: int = 20,
    max_samples_per_epoch: int = 1_000_000,
    learning_rate: float = 1e-3,
    reg_weight: float = 1e-4,
    seed: int = 42,
    device: str | None = None,
) -> tuple[LightGCN, np.ndarray, np.ndarray]:
    """Fit BPR on positive history edges and return user/item embeddings."""
    if users.size == 0:
        raise ValueError("No positive history interactions available for LightGCN.")
    torch.manual_seed(seed)
    np.random.seed(seed)
    device_obj = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model = LightGCN(n_users, n_items, dim, n_layers).to(device_obj)
    model.set_interactions(users, items, device_obj)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    positive_graph = sp.csr_matrix(
        (np.ones(users.size, dtype=np.int8), (users, items)),
        shape=(n_users, n_items),
    )
    positive_graph.sort_indices()
    if n_items < 2:
        raise ValueError("LightGCN BPR requires at least two catalog items.")
    eligible_edges = np.flatnonzero(np.diff(positive_graph.indptr)[users] < n_items)
    if eligible_edges.size == 0:
        raise ValueError("No negative item can be sampled for any user.")
    rng = np.random.default_rng(seed)

    for _epoch in range(epochs):
        order = rng.permutation(eligible_edges)
        if order.size > max_samples_per_epoch:
            order = order[:max_samples_per_epoch]
        model.train()
        batch_users = users[order]
        batch_pos = items[order]
        batch_neg = rng.integers(0, n_items, size=batch_users.size, dtype=np.int64)
        collisions = np.asarray(positive_graph[batch_users, batch_neg]).ravel() > 0
        while collisions.any():
            batch_neg[collisions] = rng.integers(0, n_items, size=int(collisions.sum()))
            collisions = np.asarray(positive_graph[batch_users, batch_neg]).ravel() > 0

        # Propagate once per epoch and optimize a large sampled BPR batch. The
        # previous mini-batch loop recomputed the entire graph hundreds of
        # times per epoch on the full Dzen data.
        user_all, item_all = model.propagate()
        u = user_all[torch.as_tensor(batch_users, dtype=torch.long, device=device_obj)]
        p = item_all[torch.as_tensor(batch_pos, dtype=torch.long, device=device_obj)]
        n = item_all[torch.as_tensor(batch_neg, dtype=torch.long, device=device_obj)]
        pos_score = (u * p).sum(dim=1)
        neg_score = (u * n).sum(dim=1)
        reg = (
            model.user_embedding(torch.as_tensor(batch_users, dtype=torch.long, device=device_obj)).pow(2).sum(dim=1)
            + model.item_embedding(torch.as_tensor(batch_pos, dtype=torch.long, device=device_obj)).pow(2).sum(dim=1)
            + model.item_embedding(torch.as_tensor(batch_neg, dtype=torch.long, device=device_obj)).pow(2).sum(dim=1)
        ).mean()
        loss = -torch.nn.functional.logsigmoid(pos_score - neg_score).mean() + reg_weight * reg
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    model.eval()
    with torch.no_grad():
        user_emb, item_emb = model.propagate()
    return model, user_emb.cpu().numpy(), item_emb.cpu().numpy()
