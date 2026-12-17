from __future__ import annotations

import ast
import csv
import gzip
from dataclasses import dataclass
from pathlib import Path

import numpy as np


@dataclass
class InteractionData:
    users: dict[str, np.ndarray]
    items: dict[str, np.ndarray]
    ratings: dict[str, np.ndarray]
    item_ids: np.ndarray
    n_users: int


def load_interactions(path: str | Path, seed: int = 42) -> InteractionData:
    rng = np.random.default_rng(seed)
    names = ("history", "attr_train", "rank_train", "valid", "test")
    user_chunks = {name: [] for name in names}
    item_chunks = {name: [] for name in names}
    rating_chunks = {name: [] for name in names}
    all_raw_items = []
    n_users = 0

    def add(name: str, user_idx: int, ratings: dict) -> None:
        if not ratings:
            return
        raw_items = np.fromiter((int(item) for item in ratings), dtype=np.int64)
        values = np.fromiter((int(value) for value in ratings.values()), dtype=np.int8)
        user_chunks[name].append(np.full(raw_items.size, user_idx, dtype=np.int32))
        item_chunks[name].append(raw_items)
        rating_chunks[name].append(values)
        if name != "test":
            all_raw_items.append(raw_items)

    with gzip.open(path, "rt", encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        for row in reader:
            train = ast.literal_eval(row["trainRatings"])
            test = ast.literal_eval(row["testRatings"])
            keys = np.asarray(list(train), dtype=object)
            order = rng.permutation(len(keys))
            n = len(keys)
            if n:
                n_history = max(1, int(n * 0.60))
                n_attr = int(n * 0.15)
                n_rank = int(n * 0.10)

                if n < 4:
                    n_history, n_attr, n_rank = n, 0, 0
                groups = {
                    "history": keys[order[:n_history]],
                    "attr_train": keys[order[n_history:n_history + n_attr]],
                    "rank_train": keys[order[n_history + n_attr:n_history + n_attr + n_rank]],
                    "valid": keys[order[n_history + n_attr + n_rank:]],
                }
                for name, selected in groups.items():
                    add(name, n_users, {key: train[key] for key in selected})
            add("test", n_users, test)
            n_users += 1

    item_ids = np.unique(np.concatenate(all_raw_items)) if all_raw_items else np.array([], dtype=np.int64)
    users: dict[str, np.ndarray] = {}
    items: dict[str, np.ndarray] = {}
    ratings: dict[str, np.ndarray] = {}
    for name in names:
        users[name] = np.concatenate(user_chunks[name]) if user_chunks[name] else np.array([], dtype=np.int32)
        raw = np.concatenate(item_chunks[name]) if item_chunks[name] else np.array([], dtype=np.int64)
        mapped = np.searchsorted(item_ids, raw)
        known = mapped < len(item_ids)
        known[known] = item_ids[mapped[known]] == raw[known]
        mapped[~known] = -1
        items[name] = mapped.astype(np.int32)
        ratings[name] = np.concatenate(rating_chunks[name]) if rating_chunks[name] else np.array([], dtype=np.int8)
    return InteractionData(users, items, ratings, item_ids, n_users)
