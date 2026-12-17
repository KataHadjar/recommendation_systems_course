"""Attractiveness training, personalized candidate aggregation and metrics."""

from __future__ import annotations

import numpy as np
import scipy.sparse as sp
from lightgbm import LGBMClassifier
from sklearn.linear_model import LogisticRegression


def _csr(data, split, n_users, n_items, positives_only=False):
    users = data.users[split]
    items = data.items[split]
    ratings = data.ratings[split]
    keep = items >= 0
    if positives_only:
        keep &= ratings == 1
    values = ratings[keep].astype(np.float32)
    if positives_only:
        values[:] = 1.0
    return sp.csr_matrix((values, (users[keep], items[keep])), shape=(n_users, n_items))


def _label_map(csr, user):
    start, end = csr.indptr[user:user + 2]
    return dict(zip(csr.indices[start:end].tolist(), csr.data[start:end].astype(np.int8).tolist()))


def _limited_seeds(seeds, limit):
    if limit is None or len(seeds) <= limit:
        return seeds
    # Spread anchors across the sorted item IDs instead of always taking the
    # lowest-ID objects from a long history.
    return seeds[np.linspace(0, len(seeds) - 1, num=limit, dtype=np.int64)]


def filter_i2i_positions(neighbors, relevance, threshold: float = 0.5):
    """Return original row positions retained by the relevance threshold."""
    valid = (neighbors >= 0) & np.isfinite(relevance) & (relevance >= threshold)
    return [np.flatnonzero(row).astype(np.uint8) for row in valid]


def _user_pair_rows(user, history, filtered_neighbors, filtered_positions,
                    edge_x, relevance, limit, original_neighbors):
    start, end = history.indptr[user:user + 2]
    seeds = _limited_seeds(history.indices[start:end], limit)
    candidate_blocks, pair_blocks = [], []
    for source in seeds:
        positions = filtered_positions[source].astype(np.int32, copy=False)
        candidates = filtered_neighbors[source]
        if candidates.size == 0:
            continue
        candidate_blocks.append(candidates)
        pair_blocks.append(np.column_stack((
            edge_x[source, positions],
            relevance[source, positions],
            positions / max(1, original_neighbors.shape[1]),
        )).astype(np.float32, copy=False))
    if not candidate_blocks:
        return np.empty(0, dtype=np.int32), np.empty((0, 5), dtype=np.float32)
    return np.concatenate(candidate_blocks), np.concatenate(pair_blocks)


def _aggregate_pair_rows(candidates, pair_rows, attractiveness, popularity):
    """Aggregate pair scores into one fixed feature row per user candidate."""
    unique_candidates, inverse = np.unique(candidates, return_inverse=True)
    counts = np.bincount(inverse, minlength=len(unique_candidates)).astype(np.float32)
    relevance = pair_rows[:, 3]
    attractiveness = np.asarray(attractiveness, dtype=np.float32)
    rel_sum = np.bincount(inverse, weights=relevance, minlength=len(unique_candidates))
    attr_sum = np.bincount(inverse, weights=attractiveness, minlength=len(unique_candidates))
    rel_max = np.full(len(unique_candidates), -np.inf, dtype=np.float32)
    attr_max = np.full(len(unique_candidates), -np.inf, dtype=np.float32)
    np.maximum.at(rel_max, inverse, relevance)
    np.maximum.at(attr_max, inverse, attractiveness)
    features = np.column_stack((
        rel_max, rel_sum / counts, rel_sum,
        attr_max, attr_sum / counts, counts,
        np.log1p(np.asarray(popularity, dtype=np.float32)[unique_candidates]),
    )).astype(np.float32)
    return unique_candidates, features


def fit_attractiveness(
    data,
    original_neighbors,
    filtered_neighbors,
    filtered_positions,
    edge_x,
    relevance,
    popularity,
    *,
    split="attr_train",
    max_seeds_per_user=20,
    max_examples=2_000_000,
    seed=42,
):
    """Fit a classifier for candidate interest using explicit 0/1 ratings.

    Training rows are (user, positive history item, generated candidate) pairs;
    labels are that user's observed rating for the candidate in attr_train.
    """
    n_users, n_items = data.n_users, len(data.item_ids)
    history = _csr(data, "history", n_users, n_items, positives_only=True)
    labels = _csr(data, split, n_users, n_items)
    xs, ys = [], []
    user_order = np.random.default_rng(seed).permutation(n_users)
    for user in user_order:
        observed = _label_map(labels, user)
        if not observed:
            continue
        candidates, pair_rows = _user_pair_rows(
            user, history, filtered_neighbors, filtered_positions, edge_x,
            relevance, max_seeds_per_user, original_neighbors,
        )
        if candidates.size:
            ratings = np.fromiter(
                (observed.get(int(candidate), -1) for candidate in candidates),
                dtype=np.int8, count=len(candidates),
            )
            keep = ratings >= 0
            if keep.any():
                xs.extend(pair_rows[keep])
                ys.extend(ratings[keep].tolist())
        if len(ys) >= max_examples:
            break
    if not xs or len(set(ys)) < 2:
        raise ValueError("Not enough positive and negative generated pairs to train attractiveness model.")
    model = LogisticRegression(max_iter=500, class_weight="balanced", random_state=seed)
    model.fit(np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int8))
    return model, int(len(ys))


def fit_final_ranker(
    data,
    original_neighbors,
    filtered_neighbors,
    filtered_positions,
    edge_x,
    relevance,
    attractiveness,
    popularity,
    *,
    split="rank_train",
    max_seeds_per_user=20,
    max_examples=2_000_000,
    seed=42,
):
    """Train the final gradient-boosted user-candidate ranker."""
    n_users, n_items = data.n_users, len(data.item_ids)
    history = _csr(data, "history", n_users, n_items, positives_only=True)
    labels = _csr(data, split, n_users, n_items)
    xs, ys = [], []
    user_order = np.random.default_rng(seed).permutation(n_users)
    for user in user_order:
        start, end = history.indptr[user:user + 2]
        if end - start == 0:
            continue
        # Bound work for unusually long histories; order is deterministic.
        observed = _label_map(labels, user)
        if not observed:
            continue
        candidate_ids, pair_rows = _user_pair_rows(
            user, history, filtered_neighbors, filtered_positions, edge_x,
            relevance, max_seeds_per_user, original_neighbors,
        )
        if candidate_ids.size:
            attrs = attractiveness.predict_proba(pair_rows)[:, 1]
            candidates, features = _aggregate_pair_rows(candidate_ids, pair_rows, attrs, popularity)
            ratings = np.fromiter(
                (observed.get(int(candidate), -1) for candidate in candidates),
                dtype=np.int8, count=len(candidates),
            )
            keep = ratings >= 0
            if keep.any():
                xs.extend(features[keep])
                ys.extend(ratings[keep].tolist())
        if len(ys) >= max_examples:
            break
    if not xs or len(set(ys)) < 2:
        raise ValueError("Not enough positive and negative generated candidates to train final ranker.")
    model = LGBMClassifier(
        objective="binary", n_estimators=300, learning_rate=0.05,
        num_leaves=31, max_depth=-1, subsample=0.8,
        colsample_bytree=0.9, class_weight="balanced",
        random_state=seed, n_jobs=-1, verbosity=-1,
    )
    model.fit(np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int8))
    return model, int(len(ys))


def user_candidate_scores(
    data, original_neighbors, filtered_neighbors, filtered_positions, edge_x, relevance,
    attractiveness, ranker, popularity, max_seeds_per_user=20,
):
    n_users, n_items = data.n_users, len(data.item_ids)
    history = _csr(data, "history", n_users, n_items, positives_only=False)
    positive_history = _csr(data, "history", n_users, n_items, positives_only=True)
    output = []
    for user in range(n_users):
        start, end = history.indptr[user:user + 2]
        seen = set(history.indices[start:end].tolist())
        pair_candidates, pair_rows = _user_pair_rows(
            user, positive_history, filtered_neighbors, filtered_positions, edge_x,
            relevance, max_seeds_per_user, original_neighbors,
        )
        # `_user_pair_rows` does not apply the seen-item mask; discard before scoring.
        keep = np.asarray([candidate not in seen for candidate in pair_candidates], dtype=bool)
        if keep.any():
            pair_matrix = pair_rows[keep]
            candidate_ids = pair_candidates[keep]
            attrs = attractiveness.predict_proba(pair_matrix)[:, 1]
            candidates, features = _aggregate_pair_rows(candidate_ids, pair_matrix, attrs, popularity)
            rel_scores = features[:, 0]
            attr_scores = features[:, 3]
            final_scores = ranker.predict_proba(features)[:, 1]
            output.append((user, candidates, rel_scores, attr_scores, final_scores, set()))
        else:
            output.append((user, np.array([], dtype=np.int32), np.array([]), np.array([]), np.array([]), set()))
    return output


def ranking_metrics(scored_users, k=10, data=None, split=None):
    """Macro Recall@k and NDCG@k; empty candidate lists score zero."""
    recalls, ndcgs = [], []
    n_targets = 0
    unknown_by_user = np.zeros(data.n_users, dtype=np.int64) if data is not None else None
    if data is not None and split is not None:
        unknown = (data.items[split] < 0) & (data.ratings[split] == 1)
        unknown_by_user = np.bincount(data.users[split][unknown], minlength=data.n_users)
    for user, candidates, _rel, _attr, scores, targets in scored_users:
        target_count = len(targets) + (int(unknown_by_user[user]) if unknown_by_user is not None else 0)
        n_targets += target_count
        if target_count == 0:
            continue
        order = np.argsort(-scores)[:k]
        recommended = candidates[order]
        hits = np.asarray([int(item in targets) for item in recommended], dtype=np.float32)
        recalls.append(float(hits.sum() / target_count))
        if len(candidates):
            dcg = float(np.sum(hits / np.log2(np.arange(2, len(hits) + 2))))
            ideal_n = min(target_count, k)
            idcg = float(np.sum(1.0 / np.log2(np.arange(2, ideal_n + 2))))
            ndcgs.append(dcg / idcg if idcg else 0.0)
        else:
            ndcgs.append(0.0)
    return {"Recall@%d" % k: float(np.mean(recalls)) if recalls else 0.0,
            "NDCG@%d" % k: float(np.mean(ndcgs)) if ndcgs else 0.0,
            "users": len(recalls), "positive_targets": n_targets}


def candidate_recall(data, split, neighbors, filtered_neighbors, max_seeds_per_user=20, limit=100):
    """Macro recall among the first `limit` unique, unseen user candidates."""
    n_users, n_items = data.n_users, len(data.item_ids)
    history = _csr(data, "history", n_users, n_items)
    positive_history = _csr(data, "history", n_users, n_items, positives_only=True)
    targets = _csr(data, split, n_users, n_items)
    result = {"before": [], "after": []}
    for user in range(n_users):
        hs, he = positive_history.indptr[user:user + 2]
        seeds = _limited_seeds(positive_history.indices[hs:he], max_seeds_per_user)
        ts, te = targets.indptr[user:user + 2]
        target_items = set(targets.indices[ts:te][targets.data[ts:te] == 1].tolist())
        if not target_items:
            continue
        seen = set(history.indices[history.indptr[user]:history.indptr[user + 1]].tolist())
        before, after = [], []
        before_seen, after_seen = set(), set()
        for source in seeds:
            if len(before) < limit:
                for candidate in neighbors[source]:
                    candidate = int(candidate)
                    if candidate >= 0 and candidate not in seen and candidate not in before_seen:
                        before_seen.add(candidate)
                        before.append(candidate)
                        if len(before) == limit:
                            break
            if len(after) < limit:
                for candidate in filtered_neighbors[source]:
                    candidate = int(candidate)
                    if candidate >= 0 and candidate not in seen and candidate not in after_seen:
                        after_seen.add(candidate)
                        after.append(candidate)
                        if len(after) == limit:
                            break
            if len(before) == limit and len(after) == limit:
                break
        result["before"].append(len(set(before) & target_items) / len(target_items))
        result["after"].append(len(set(after) & target_items) / len(target_items))
    return {name: float(np.mean(vals)) if vals else 0.0 for name, vals in result.items()}


def grouped_pair_ndcg(data, original_neighbors, filtered_neighbors, filtered_positions, edge_x, relevance,
                      attractiveness, split="valid", max_seeds_per_user=20, k=10):
    """Compare relevance and attractiveness in identical (user, source) groups."""
    n_users, n_items = data.n_users, len(data.item_ids)
    history = _csr(data, "history", n_users, n_items, positives_only=True)
    labels = _csr(data, split, n_users, n_items)
    rel_values, attr_values = [], []

    def ndcg_binary(y, scores):
        order = np.argsort(-scores)[:k]
        gains = y[order]
        dcg = float(np.sum(gains / np.log2(np.arange(2, len(gains) + 2))))
        ideal = np.sort(y)[::-1][:k]
        idcg = float(np.sum(ideal / np.log2(np.arange(2, len(ideal) + 2))))
        return dcg / idcg if idcg else 0.0

    for user in range(n_users):
        hs, he = history.indptr[user:user + 2]
        seeds = _limited_seeds(history.indices[hs:he], max_seeds_per_user)
        observed = _label_map(labels, user)
        if not observed:
            continue
        for source in seeds:
            candidates = filtered_neighbors[source]
            positions = filtered_positions[source].astype(np.int32, copy=False)
            if candidates.size == 0:
                continue
            y_all = np.fromiter(
                (observed.get(int(candidate), -1) for candidate in candidates),
                dtype=np.int8, count=len(candidates),
            )
            keep = y_all >= 0
            if not keep.any():
                continue
            candidates = candidates[keep]
            positions = positions[keep]
            y = y_all[keep].astype(np.float32)
            if y.sum() == 0:
                continue
            rows = np.column_stack((
                edge_x[source, positions], relevance[source, positions],
                positions / max(1, original_neighbors.shape[1]),
            )).astype(np.float32, copy=False)
            rel = relevance[source, positions]
            attr = attractiveness.predict_proba(rows)[:, 1]
            rel_values.append(ndcg_binary(y, rel))
            attr_values.append(ndcg_binary(y, attr))
    return {
        "groups": len(rel_values),
        "NDCG@%d relevance" % k: float(np.mean(rel_values)) if rel_values else 0.0,
        "NDCG@%d attractiveness" % k: float(np.mean(attr_values)) if attr_values else 0.0,
    }


def popularity_baseline(data, popularity, k=10):
    """Top-k global-popularity list per user, excluding the user's history."""
    n_users, n_items = data.n_users, len(data.item_ids)
    history = _csr(data, "history", n_users, n_items, positives_only=False)
    order = np.argsort(-popularity)
    output = []
    for user in range(n_users):
        start, end = history.indptr[user:user + 2]
        seen = set(history.indices[start:end].tolist())
        chosen = []
        for item in order:
            if int(item) not in seen:
                chosen.append(int(item))
                if len(chosen) == k:
                    break
        candidates = np.asarray(chosen, dtype=np.int32)
        scores = popularity[candidates].astype(np.float32)
        output.append((user, candidates, scores, scores, scores, set()))
    return output


def attach_targets(scored_users, data, split):
    """Attach ground truth in place after recommendations have already been scored."""
    labels = _csr(data, split, data.n_users, len(data.item_ids))
    for index, (user, candidates, rel, attr, scores, _) in enumerate(scored_users):
        start, end = labels.indptr[user:user + 2]
        targets = set(labels.indices[start:end][labels.data[start:end] == 1].tolist())
        scored_users[index] = (user, candidates, rel, attr, scores, targets)
    return scored_users

