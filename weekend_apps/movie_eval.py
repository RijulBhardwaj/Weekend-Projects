"""Offline evaluation of the Movie Night recommenders (precision@k / recall@k on a held-out split).

Protocol: every user's ratings are randomly split 80/20 (seeded). The recommender is built from the 80%
only. A user's *seeds* are their train ratings >= ``like``; *relevant* items are their held-out ratings
>= ``like`` that exist in the recommendable catalog. We recommend ``k`` movies the user has not rated in
train and count hits. Users with fewer than ``min_seeds`` seeds or no relevant item are skipped.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from weekend_apps.movies import DEFAULT_ALPHA, MovieRecommender


def split_ratings(ratings: pd.DataFrame, test_frac: float = 0.2, seed: int = 42):
    """Per-user random split. Returns (train, test)."""
    shuffled = ratings.sample(frac=1.0, random_state=seed)
    pos = shuffled.groupby("userId").cumcount()
    n = shuffled.groupby("userId")["rating"].transform("size")
    is_test = pos < np.floor(n * test_frac)
    return shuffled[~is_test], shuffled[is_test]


def evaluate(
    movies: pd.DataFrame,
    ratings: pd.DataFrame,
    k: int = 10,
    like: float = 4.0,
    min_seeds: int = 3,
    alphas=(0.0, DEFAULT_ALPHA, 1.0),
    seed: int = 42,
    max_users: int | None = None,
) -> pd.DataFrame:
    """Return one row per method with precision@k, recall@k, diversity, novelty, coverage and user count."""
    train, test = split_ratings(ratings, seed=seed)
    rec = MovieRecommender(movies, train)
    catalog = set(int(m) for m in rec.item_ids)
    seen = train.groupby("userId")["movieId"].apply(set)
    seeds = (
        train[train["rating"] >= like]
        .groupby("userId")["movieId"]
        .apply(lambda s: [int(m) for m in s if m in catalog])
    )
    relevant = (
        test[test["rating"] >= like]
        .groupby("userId")["movieId"]
        .apply(lambda s: {int(m) for m in s if m in catalog})
    )
    users = [u for u in seeds.index if len(seeds[u]) >= min_seeds and u in relevant.index and relevant[u]]
    if max_users:
        users = users[:max_users]
    popular = [int(m) for m in rec.counts.sort_values(ascending=False).index]

    methods: dict[str, callable] = {"Popularity": lambda u: [m for m in popular if m not in seen[u]][:k]}
    for a in alphas:
        name = {0.0: "Collaborative (KNN)", 1.0: "Content (genres)"}.get(a, f"Hybrid (content weight {a:g})")
        methods[name] = lambda u, a=a: [m for m, _, _ in rec.rank(seeds[u], k, alpha=a, exclude=seen[u])]

    rows = []
    for name, fn in methods.items():
        prec, recall, div, nov, shown = [], [], [], [], set()
        for u in users:
            ids = fn(u)
            hits = len(set(ids) & relevant[u])
            prec.append(hits / k)
            recall.append(hits / len(relevant[u]))
            shown.update(ids)
            if ids:
                pop = rec.counts.loc[ids].to_numpy() / rec.n_users
                nov.append(float(np.mean(-np.log2(pop))))
                r_ = [rec._row[m] for m in ids]
                sub = rec._content_raw[np.ix_(r_, r_)]
                div.append(1.0 - sub.sum() / (len(r_) * (len(r_) - 1)) if len(r_) > 1 else 0.0)
        rows.append(
            {
                "Method": name,
                f"Precision@{k}": float(np.mean(prec)),
                f"Recall@{k}": float(np.mean(recall)),
                "Diversity": float(np.mean(div)),
                "Novelty": float(np.mean(nov)),
                "Catalog coverage": len(shown) / len(catalog),
                "Users": len(users),
            }
        )
    return pd.DataFrame(rows)
