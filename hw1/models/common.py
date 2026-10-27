import numpy as np


def recommend_scores(scores, seen, k=10):
    scores = np.asarray(scores, dtype=float).copy()
    if seen:
        scores[np.fromiter(seen, dtype=int)] = -np.inf
    k = min(k, np.isfinite(scores).sum())
    if k <= 0:
        return np.array([], dtype=int)
    idx = np.argpartition(scores, -k)[-k:]
    return idx[np.lexsort((idx, -scores[idx]))]


def ranking_metrics(recs, relevant, k=10):
    if not relevant:
        return {"recall": np.nan, "ndcg": np.nan}
    ranked = list(recs[:k])
    hits = np.array([int(i in relevant) for i in ranked], dtype=float)
    recall = hits.sum() / len(relevant)
    discounts = 1.0 / np.log2(np.arange(2, len(hits) + 2))
    dcg = float((hits * discounts).sum())
    ideal = min(len(relevant), k)
    idcg = float((1.0 / np.log2(np.arange(2, ideal + 2))).sum())
    return {"recall": recall, "ndcg": dcg / idcg}
