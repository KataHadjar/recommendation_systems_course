"""Text features, LightGCN item neighbours, and relevance filtering."""

from __future__ import annotations

from pathlib import Path

import faiss
import numpy as np
import scipy.sparse as sp
from scipy.sparse import vstack
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import LogisticRegression


def build_text_tfidf(meta_path: str | Path, item_ids: np.ndarray, cache_dir: str | Path, batch_size: int = 500):
    """Build memory-bounded sparse hashed word TF-IDF features."""
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "item_tfidf_700_2pow16.npz"
    if cache_path.exists():
        return sp.load_npz(cache_path).tocsr()

    vectorizer = HashingVectorizer(
        n_features=2**16, alternate_sign=False, binary=True,
        norm=None, ngram_range=(1, 2), dtype=np.float32,
    )
    text_blocks, row_blocks = [], []
    batch_text, batch_rows = [], []
    with gzip_open_text(meta_path) as reader:
        for row in reader:
            raw_id = int(row["itemId"])
            idx = int(np.searchsorted(item_ids, raw_id))
            if idx >= len(item_ids) or item_ids[idx] != raw_id:
                continue
            # A short prefix and compact hashing space bound sparse-matrix memory.
            title = row.get("title") or ""
            content = (row.get("content") or "")[:700]
            batch_text.append(f"{title} {content}")
            batch_rows.append(idx)
            if len(batch_text) >= batch_size:
                text_blocks.append(vectorizer.transform(batch_text))
                row_blocks.append(np.asarray(batch_rows, dtype=np.int32))
                batch_text, batch_rows = [], []
    if batch_text:
        text_blocks.append(vectorizer.transform(batch_text))
        row_blocks.append(np.asarray(batch_rows, dtype=np.int32))

    if text_blocks:
        rows = np.concatenate(row_blocks)
        counts = vstack(text_blocks, format="csr")
        coo = counts.tocoo()
        counts = sp.coo_matrix(
            (coo.data, (rows[coo.row], coo.col)),
            shape=(len(item_ids), counts.shape[1]), dtype=np.float32,
        ).tocsr()
        tfidf = TfidfTransformer(sublinear_tf=True, norm="l2").fit_transform(counts).tocsr()
    else:
        tfidf = sp.csr_matrix((len(item_ids), 2**16), dtype=np.float32)
    sp.save_npz(cache_path, tfidf)
    return tfidf


def gzip_open_text(path):
    import csv
    import gzip
    import sys

    # Article bodies in item_meta.gz can exceed csv's 128 KiB default.
    csv.field_size_limit(sys.maxsize)
    stream = gzip.open(path, "rt", encoding="utf-8", newline="")
    return _DictReaderContext(stream)


class _DictReaderContext:
    def __init__(self, stream):
        import csv
        self.stream = stream
        self.reader = csv.DictReader(stream)

    def __enter__(self):
        return self.reader

    def __exit__(self, *_):
        self.stream.close()


def build_i2i(item_embeddings: np.ndarray, top_k: int = 100, ef_search: int = 128,
              active_items: np.ndarray | None = None):
    """Approximate cosine-neighbour lists for warm items using FAISS HNSW."""
    vectors = np.asarray(item_embeddings, dtype=np.float32).copy()
    active = np.arange(len(vectors), dtype=np.int32) if active_items is None else np.flatnonzero(active_items).astype(np.int32)
    if active.size == 0:
        raise ValueError("No active item embeddings to build i2i lists.")
    active_vectors = vectors[active]
    norms = np.linalg.norm(active_vectors, axis=1, keepdims=True)
    active_vectors /= np.maximum(norms, 1e-12)
    index = faiss.IndexHNSWFlat(active_vectors.shape[1], 32, faiss.METRIC_INNER_PRODUCT)
    index.hnsw.efConstruction = 200
    index.hnsw.efSearch = ef_search
    index.add(active_vectors)
    k = min(top_k + 1, len(active_vectors))
    scores, ids = index.search(active_vectors, k)
    out_ids = np.full((len(vectors), top_k), -1, dtype=np.int32)
    out_scores = np.full((len(vectors), top_k), -1.0, dtype=np.float32)
    for local_source, source in enumerate(active):
        keep = ids[local_source] != local_source
        local_ids = ids[local_source][keep][:top_k]
        selected_ids = active[local_ids]
        selected_scores = scores[local_source][keep][:top_k]
        out_ids[source, :len(selected_ids)] = selected_ids
        out_scores[source, :len(selected_scores)] = selected_scores
    return out_ids, out_scores


def pair_features(sources, candidates, text_tfidf, item_embeddings, popularity):
    """Features for an item pair: text cosine, graph cosine and candidate popularity."""
    sources = np.asarray(sources, dtype=np.int32)
    candidates = np.asarray(candidates, dtype=np.int32)
    text_sim = np.asarray(text_tfidf[sources].multiply(text_tfidf[candidates]).sum(axis=1)).ravel()
    graph_sim = np.einsum("ij,ij->i", item_embeddings[sources], item_embeddings[candidates])
    pop = np.log1p(np.asarray(popularity, dtype=np.float32)[candidates])
    return np.column_stack([text_sim, graph_sim, pop]).astype(np.float32)


def fit_relevance(neighbors, text_tfidf, item_embeddings, popularity, seed=42):
    """Train a pair classifier from source-wise pseudo-labels based on text TF-IDF.

    For each source, the most text-similar candidate quartile is pseudo-positive,
    the least similar quartile pseudo-negative; middle pairs are left unlabeled.
    """
    valid = neighbors >= 0
    sources = np.broadcast_to(np.arange(len(neighbors))[:, None], neighbors.shape)[valid]
    candidates = neighbors[valid]
    normalized_embeddings = np.asarray(item_embeddings, dtype=np.float32).copy()
    normalized_embeddings /= np.maximum(
        np.linalg.norm(normalized_embeddings, axis=1, keepdims=True), 1e-12
    )
    # Sparse row-gather and elementwise multiplication can briefly duplicate
    # large parts of the TF-IDF matrix. Bound those temporaries by scoring pairs
    # in chunks rather than materializing all 10M+ edges at once.
    x = np.empty((len(candidates), 3), dtype=np.float32)
    for start in range(0, len(candidates), 100_000):
        end = min(start + 100_000, len(candidates))
        x[start:end] = pair_features(
            sources[start:end], candidates[start:end], text_tfidf,
            normalized_embeddings, popularity,
        )
    labels = np.zeros(len(x), dtype=np.int8)
    selected = np.zeros(len(x), dtype=bool)
    offset = 0
    for source in range(len(neighbors)):
        n = int(valid[source].sum())
        if n < 4:
            offset += n
            continue
        sims = x[offset:offset + n, 0]
        order = np.argsort(sims, kind="stable")
        q = max(1, n // 4)
        labels[offset + order[-q:]] = 1
        selected[offset + order[-q:]] = True
        labels[offset + order[:q]] = 0
        selected[offset + order[:q]] = True
        offset += n
    model = LogisticRegression(max_iter=300, class_weight="balanced", random_state=seed)
    model.fit(x[selected], labels[selected])
    relevance = np.full(neighbors.shape, np.nan, dtype=np.float32)
    relevance[valid] = model.predict_proba(x)[:, 1]
    edge_x = np.zeros((*neighbors.shape, x.shape[1]), dtype=np.float32)
    edge_x[valid] = x
    return model, relevance, edge_x


def filter_i2i(neighbors, relevance, threshold: float = 0.5):
    """Remove invalid and low-relevance candidates while preserving list order."""
    filtered = []
    for ids, scores in zip(neighbors, relevance):
        keep = (ids >= 0) & np.isfinite(scores) & (scores >= threshold)
        filtered.append(ids[keep])
    return filtered

