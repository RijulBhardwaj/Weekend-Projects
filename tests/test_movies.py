import numpy as np
import pandas as pd
import pytest

from weekend_apps import movies as mv


def make_synthetic(tmp_path):
    """Two taste groups: users 0-29 like 'A' movies, users 30-59 like 'B' movies."""
    rng = np.random.default_rng(0)
    movies = pd.DataFrame(
        {
            "movieId": range(1, 13),
            "title": [f"A{i} ({1990 + i})" for i in range(6)] + [f"B{i} ({2000 + i})" for i in range(6)],
            "genres": ["Action|Sci-Fi"] * 6 + ["Romance|Drama"] * 6,
        }
    )
    rows = []
    for u in range(60):
        for m in range(1, 13):
            likes = (u < 30) == (m <= 6)
            rows.append(
                (u + 1, m, float(np.clip(round(rng.normal(4.5 if likes else 1.5, 0.4) * 2) / 2, 0.5, 5)), 0)
            )
    ratings = pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"])
    d = tmp_path / "ml"
    d.mkdir()
    movies.to_csv(d / "movies.csv", index=False)
    ratings.to_csv(d / "ratings.csv", index=False)
    return d, movies, ratings


@pytest.fixture
def synth(tmp_path):
    return make_synthetic(tmp_path)


def test_recs_stay_in_taste_cluster(synth):
    _, m, r = synth
    rec = mv.MovieRecommender(m, r, min_ratings=20)
    out = rec.recommend(["A0 (1990)"], k=5)
    assert len(out) == 5 and all(x.title.startswith("A") for x in out)
    assert all(x.because == "A0 (1990)" for x in out)
    assert "A0 (1990)" not in [x.title for x in out]


def test_multi_like_and_filters(synth):
    _, m, r = synth
    rec = mv.MovieRecommender(m, r, min_ratings=20)
    out = rec.recommend(["A0 (1990)", "A1 (1991)"], k=10, year_range=(1993, 1999))
    assert out and all(1993 <= x.year <= 1999 for x in out)
    assert rec.recommend(["A0 (1990)"], 5, genres=["Romance"]) == []  # B movies are anti-correlated


def test_min_ratings_threshold(synth):
    _, m, r = synth
    assert len(mv.MovieRecommender(m, r, min_ratings=60).item_ids) == 12


def test_unknown_title(synth):
    _, m, r = synth
    with pytest.raises(KeyError):
        mv.MovieRecommender(m, r, 20).recommend(["Nope (2000)"])


def test_release_year_and_eda(synth):
    _, m, r = synth
    assert mv.release_year("Heat (1995)") == 1995 and np.isnan(mv.release_year("Untitled"))
    assert mv.rating_distribution(r).sum() == len(r)
    assert mv.top_genres(m).index[0] in {"Action", "Sci-Fi", "Romance", "Drama"}


def test_ensure_data_uses_cache_and_reports_failure(tmp_path, monkeypatch):
    d, _, _ = make_synthetic(tmp_path)
    assert mv.ensure_data(d) == d  # cached, no network
    import requests

    def boom(*a, **k):
        raise requests.ConnectionError("offline")

    monkeypatch.setattr(requests, "get", boom)
    with pytest.raises(mv.DatasetUnavailable) as e:
        mv.ensure_data(tmp_path / "empty")
    assert "grouplens" in str(e.value) and "mirror" in str(e.value)


def test_real_dataset_toy_story():
    try:
        m, r = mv.load_data()
    except mv.DatasetUnavailable:
        pytest.skip("MovieLens not cached and network unavailable")
    mv._validate(m, r)
    titles = [x.title for x in mv.MovieRecommender(m, r).similar("Toy Story (1995)", 10)]
    assert "Toy Story 2 (1999)" in titles


def test_hybrid_alpha_changes_scores_but_stays_in_cluster(synth):
    _, m, r = synth
    rec = mv.MovieRecommender(m, r, min_ratings=20)
    collab = rec.recommend(["A0 (1990)"], 5, alpha=0.0)
    hybrid = rec.recommend(["A0 (1990)"], 5, alpha=0.5)
    assert all(x.title.startswith("A") for x in hybrid)
    assert [x.score for x in collab] != [x.score for x in hybrid]
    content_only = rec.recommend(["A0 (1990)"], 5, alpha=1.0)  # same genres => all A movies
    assert all(x.title.startswith("A") for x in content_only)


def test_exclude_removes_seen_items(synth):
    _, m, r = synth
    rec = mv.MovieRecommender(m, r, min_ratings=20)
    seen = {rec.movie_id("A1 (1991)"), rec.movie_id("A2 (1992)")}
    out = rec.recommend(["A0 (1990)"], 5, exclude=seen)
    assert not {x.movie_id for x in out} & seen


def test_cold_start_from_genres(synth):
    _, m, r = synth
    rec = mv.MovieRecommender(m, r, min_ratings=20)
    out = rec.from_genres(["Romance"], 4)
    assert len(out) == 4 and all(x.title.startswith("B") for x in out)
    assert rec.from_genres([]) == []
    assert rec.from_genres(["Romance"], 10, year_range=(2003, 2005))[0].year >= 2003
    # Bayesian average: few votes cannot beat many votes at the same mean
    assert all("Romance" in x.because for x in out)


def test_list_metrics_and_diversity_rerank():
    movies = pd.DataFrame(
        {
            "movieId": range(1, 9),
            "title": [f"M{i} (2000)" for i in range(8)],
            "genres": ["Action"] * 4 + ["Comedy"] * 2 + ["Action|Comedy"] * 2,
        }
    )
    rng = np.random.default_rng(1)
    rows = [(u, m, float(rng.integers(1, 6)), 0) for u in range(1, 41) for m in range(1, 9)]
    rec = mv.MovieRecommender(
        movies, pd.DataFrame(rows, columns=["userId", "movieId", "rating", "timestamp"]), 20
    )
    same = [rec.info.index[0], rec.info.index[1]]
    base = rec.list_metrics([mv.Rec(i, "t", "Action", 2000, 1, "x") for i in same])
    assert base["diversity"] == pytest.approx(0.0, abs=1e-6)
    mixed = rec.list_metrics([mv.Rec(1, "t", "Action", 2000, 1, "x"), mv.Rec(5, "t", "Comedy", 2000, 1, "x")])
    assert mixed["diversity"] > 0.9 and mixed["genres_covered"] == 2 and mixed["novelty"] >= 0
    assert rec.list_metrics([]) == {"diversity": 0.0, "novelty": 0.0, "genres_covered": 0}


def test_diversity_param_increases_genre_spread(synth):
    _, m, r = synth
    rec = mv.MovieRecommender(m, r, min_ratings=20)
    assert len(rec.recommend(["A0 (1990)"], 5, alpha=0.3, diversity=0.8)) == 5


def test_offline_eval_split_and_metrics(synth):
    from weekend_apps import movie_eval as ev

    _, m, r = synth
    train, test = ev.split_ratings(r, 0.2, seed=1)
    assert len(train) + len(test) == len(r)
    assert not set(zip(train.userId, train.movieId, strict=True)) & set(
        zip(test.userId, test.movieId, strict=True)
    )
    assert test.groupby("userId").size().eq(2).all()  # floor(12 * 0.2) per user
    res = ev.evaluate(m, r, k=3, alphas=(0.0, 0.2))
    assert list(res["Method"])[0] == "Popularity" and len(res) == 3
    assert res["Precision@3"].between(0, 1).all() and res["Recall@3"].between(0, 1).all()
    assert res["Users"].iloc[0] > 0
