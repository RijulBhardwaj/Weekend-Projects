import numpy as np
import pandas as pd
import pytest

from weekend_apps import movies as mv


def make_synthetic(tmp_path):
    """Two taste groups: users 0-29 like 'A' movies, users 30-59 like 'B' movies."""
    rng = np.random.default_rng(0)
    movies = pd.DataFrame({
        "movieId": range(1, 13),
        "title": [f"A{i} ({1990 + i})" for i in range(6)] + [f"B{i} ({2000 + i})" for i in range(6)],
        "genres": ["Action|Sci-Fi"] * 6 + ["Romance|Drama"] * 6,
    })
    rows = []
    for u in range(60):
        for m in range(1, 13):
            likes = (u < 30) == (m <= 6)
            rows.append((u + 1, m, float(np.clip(round(rng.normal(4.5 if likes else 1.5, 0.4) * 2) / 2, 0.5, 5)), 0))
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
    assert rec.recommend(["A0 (1990)"], 5, genres=["Romance"]) == []   # B movies are anti-correlated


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
    assert mv.ensure_data(d) == d                       # cached, no network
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
