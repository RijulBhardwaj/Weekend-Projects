"""Movie Night: hybrid (collaborative KNN + genre content) recommender on MovieLens ml-latest-small.

Pure module, no Streamlit imports. The dataset is not committed (license); it is downloaded
at runtime into ``data_cache/`` (gitignored).
"""

from __future__ import annotations

import io
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.neighbors import NearestNeighbors

DATA_DIR = Path(__file__).resolve().parent.parent / "data_cache" / "ml-latest-small"
GROUPLENS_ZIP = "https://files.grouplens.org/datasets/movielens/ml-latest-small.zip"
# Verified mirror: Hugging Face dataset repo holding the unmodified ml-latest-small CSVs.
MIRROR_BASE = "https://huggingface.co/datasets/johnidouglas/movie_lens_small_latest/resolve/main/"
EXPECTED = {"ratings": 100836, "movies": 9742, "users": 610}  # genuine ml-latest-small (2018)
TIMEOUT = 45


class DatasetUnavailable(RuntimeError):
    """Raised when every download source failed."""


def _validate(movies: pd.DataFrame, ratings: pd.DataFrame) -> None:
    if (
        len(ratings) != EXPECTED["ratings"]
        or len(movies) != EXPECTED["movies"]
        or ratings["userId"].nunique() != EXPECTED["users"]
    ):
        raise ValueError("downloaded data does not match ml-latest-small row counts")


def _from_grouplens(requests) -> tuple[bytes, bytes]:
    r = requests.get(GROUPLENS_ZIP, timeout=TIMEOUT)
    r.raise_for_status()
    with zipfile.ZipFile(io.BytesIO(r.content)) as z:
        return z.read("ml-latest-small/movies.csv"), z.read("ml-latest-small/ratings.csv")


def _from_mirror(requests) -> tuple[bytes, bytes]:
    out = []
    for name in ("movies.csv", "ratings.csv"):
        r = requests.get(MIRROR_BASE + name, timeout=TIMEOUT)
        r.raise_for_status()
        out.append(r.content)
    return out[0], out[1]


def ensure_data(data_dir: Path = DATA_DIR) -> Path:
    """Return the cache dir, downloading (GroupLens first, then the mirror) if needed."""
    data_dir = Path(data_dir)
    if (data_dir / "movies.csv").exists() and (data_dir / "ratings.csv").exists():
        return data_dir
    import requests

    errors = []
    for label, fetch in (("files.grouplens.org", _from_grouplens), ("huggingface.co mirror", _from_mirror)):
        try:
            movies_b, ratings_b = fetch(requests)
            _validate(pd.read_csv(io.BytesIO(movies_b)), pd.read_csv(io.BytesIO(ratings_b)))
        except Exception as e:  # noqa: BLE001 - report every failure to the user
            errors.append(f"{label}: {type(e).__name__}: {str(e)[:120]}")
            continue
        data_dir.mkdir(parents=True, exist_ok=True)
        (data_dir / "movies.csv").write_bytes(movies_b)
        (data_dir / "ratings.csv").write_bytes(ratings_b)
        (data_dir / "SOURCE.txt").write_text(label + "\n")
        return data_dir
    raise DatasetUnavailable("Could not download MovieLens ml-latest-small. " + " | ".join(errors))


def load_data(data_dir: Path | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    d = ensure_data(data_dir or DATA_DIR)
    return pd.read_csv(d / "movies.csv"), pd.read_csv(d / "ratings.csv")


def release_year(title: str) -> float:
    m = re.search(r"\((\d{4})\)\s*$", title.strip())
    return float(m.group(1)) if m else np.nan


# ------------------------------------------------------------------------- model
DEFAULT_ALPHA = 0.2  # content weight in the hybrid; chosen by the offline evaluation (see README)


@dataclass
class Rec:
    movie_id: int
    title: str
    genres: str
    year: float
    score: float
    because: str


def _normalize(sim: np.ndarray) -> np.ndarray:
    """Scale positive similarities so their 99th percentile is 1 (one scale for collaborative and content)."""
    pos = sim[sim > 0]
    if pos.size == 0:
        return sim
    return np.clip(sim / np.quantile(pos, 0.99), 0.0, 1.0)


class MovieRecommender:
    """Hybrid item-item recommender.

    * collaborative: cosine KNN over the user-mean-centered item x user rating matrix;
    * content: cosine over TF-IDF of genre tokens;
    * ``alpha`` blends them (0 = collaborative only, 1 = content only);
    * cold start: ``from_genres`` ranks by Bayesian-average rating when the user has no favourites yet;
    * ``diversity`` re-ranks with MMR so the list is not ten near-duplicates.
    """

    def __init__(
        self, movies: pd.DataFrame, ratings: pd.DataFrame, min_ratings: int = 20, n_neighbors: int = 200
    ):
        counts = ratings.groupby("movieId").size()
        keep = counts[counts >= min_ratings].index
        r = ratings[ratings["movieId"].isin(keep)].copy()
        r["centered"] = r["rating"] - r.groupby("userId")["rating"].transform("mean")
        r.loc[r["centered"] == 0, "centered"] = 1e-6  # keep explicit "average" ratings in the sparse matrix
        self.item_ids = np.sort(r["movieId"].unique())
        users = np.sort(r["userId"].unique())
        self._row = {m: i for i, m in enumerate(self.item_ids)}
        rows = r["movieId"].map(self._row).to_numpy()
        cols = np.searchsorted(users, r["userId"].to_numpy())
        self.matrix = csr_matrix(
            (r["centered"].to_numpy(), (rows, cols)), shape=(len(self.item_ids), len(users))
        )
        self.counts = counts.loc[self.item_ids]
        self.mean_rating = r.groupby("movieId")["rating"].mean().loc[self.item_ids]
        self.global_mean = float(r["rating"].mean())
        self.n_users = int(ratings["userId"].nunique())
        info = movies.set_index("movieId").loc[self.item_ids]
        self.info = info.assign(year=info["title"].map(release_year))
        n = len(self.item_ids)
        k = min(n_neighbors, n)
        self.nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute").fit(self.matrix)
        dist, idx = self.nn.kneighbors(self.matrix)
        collab = np.zeros((n, n), dtype=np.float32)
        np.put_along_axis(collab, idx, np.clip(1.0 - dist, 0.0, None).astype(np.float32), axis=1)
        np.fill_diagonal(collab, 0.0)
        # content: genre TF-IDF (rare genres weigh more), cosine similarity
        tf = TfidfVectorizer(
            tokenizer=lambda g: [x for x in g.split("|") if x != "(no genres listed)"],
            lowercase=False,
            token_pattern=None,
        )
        g = tf.fit_transform(self.info["genres"])
        content = (g @ g.T).toarray().astype(np.float32)
        np.fill_diagonal(content, 0.0)
        self._content_raw = content
        self._collab = _normalize(collab)
        self._content = _normalize(content)
        self.min_ratings = min_ratings

    # lookup
    def titles(self) -> list[str]:
        """Titles of recommendable movies, most-rated first."""
        return list(self.info["title"].loc[self.counts.sort_values(ascending=False).index])

    def genres(self) -> list[str]:
        return sorted({g for gs in self.info["genres"] for g in gs.split("|") if g != "(no genres listed)"})

    def movie_id(self, title: str) -> int:
        hit = self.info.index[self.info["title"] == title]
        if len(hit) == 0:
            raise KeyError(title)
        return int(hit[0])

    def _passes(self, mid: int, genres, year_range) -> bool:
        row = self.info.loc[mid]
        if genres and not set(genres) & set(row["genres"].split("|")):
            return False
        if year_range and not np.isnan(row["year"]) and not (year_range[0] <= row["year"] <= year_range[1]):
            return False
        return True

    def similar(self, title: str, k: int = 10, genres=None, year_range=None, alpha: float = 0.0) -> list[Rec]:
        return self.recommend([title], k, genres, year_range, alpha=alpha)

    def rank(
        self,
        liked_ids,
        k: int = 10,
        genres=None,
        year_range=None,
        alpha: float = 0.0,
        diversity: float = 0.0,
        exclude=None,
    ) -> list[tuple[int, float, int]]:
        """Top-k (movie_id, score, because_movie_id). Score = mean blended similarity to the liked movies.

        ``exclude`` are extra movie ids never to recommend (e.g. everything the user has already rated).
        """
        alpha = float(np.clip(alpha, 0.0, 1.0))
        rows = [self._row[m] for m in liked_ids]
        sim = (1.0 - alpha) * self._collab[rows] + alpha * self._content[rows]  # (liked, items)
        score = sim.mean(axis=0)
        blocked = set(liked_ids) | set(exclude or ())
        for mid in blocked:
            if mid in self._row:
                score[self._row[mid]] = 0.0
        limit = max(100, 10 * k) if diversity > 0 else k
        pool = []
        for j in np.argsort(-score):  # lazy: stop as soon as enough candidates pass the filters
            if score[j] <= 0 or len(pool) >= limit:
                break
            if not (genres or year_range) or self._passes(int(self.item_ids[j]), genres, year_range):
                pool.append(int(j))
        chosen = self._mmr(pool, score, k, diversity) if diversity > 0 and pool else pool[:k]
        return [
            (int(self.item_ids[j]), float(score[j]), int(liked_ids[int(np.argmax(sim[:, j]))]))
            for j in chosen
        ]

    def _mmr(self, pool, score, k, lam) -> list[int]:
        """Maximal marginal relevance: balance score against genre similarity to what is already chosen."""
        top = max(float(score[pool[0]]), 1e-9)
        chosen: list[int] = []
        rest = list(pool)
        while rest and len(chosen) < k:

            def value(j):
                redundancy = max((self._content_raw[j, c] for c in chosen), default=0.0)
                return (1.0 - lam) * score[j] / top - lam * float(redundancy)

            best = max(rest, key=value)
            chosen.append(best)
            rest.remove(best)
        return chosen

    def recommend(
        self,
        liked_titles,
        k: int = 10,
        genres=None,
        year_range=None,
        alpha: float = 0.0,
        diversity: float = 0.0,
        exclude=None,
    ) -> list[Rec]:
        """Top-k unseen movies for a set of liked titles (see ``rank``)."""
        liked = [self.movie_id(t) for t in liked_titles]
        out = []
        for mid, sc, why in self.rank(liked, k, genres, year_range, alpha, diversity, exclude):
            row = self.info.loc[mid]
            out.append(Rec(mid, row["title"], row["genres"], row["year"], sc, self.info.loc[why, "title"]))
        return out

    def from_genres(self, genres, k: int = 10, year_range=None, min_votes: int = 50) -> list[Rec]:
        """Cold start (no favourites yet): best-rated popular movies in the chosen genres.

        Ranked by number of chosen genres matched, then Bayesian-average rating
        ``(v*R + m*C) / (v + m)`` so a film with 20 five-star votes cannot beat a proven classic.
        """
        wanted = set(genres)
        if not wanted:
            return []
        v = self.counts.astype(float)
        wr = (v * self.mean_rating + min_votes * self.global_mean) / (v + min_votes)
        rows = []
        for mid in self.item_ids:
            gs = set(self.info.at[mid, "genres"].split("|"))
            hit = len(gs & wanted)
            if hit and self._passes(int(mid), None, year_range):
                rows.append((hit, float(wr.loc[mid]), int(mid)))
        rows.sort(reverse=True)
        label = ", ".join(sorted(wanted))
        return [
            Rec(
                m,
                self.info.at[m, "title"],
                self.info.at[m, "genres"],
                self.info.at[m, "year"],
                w,
                f"Popular and well rated in {label}",
            )
            for _, w, m in rows[:k]
        ]

    def list_metrics(self, recs: list[Rec]) -> dict:
        """Beyond-accuracy qualities of a recommendation list.

        diversity: mean pairwise genre dissimilarity (0 = identical genres, 1 = nothing shared).
        novelty: mean -log2(share of users who rated the movie); higher = less mainstream.
        """
        if not recs:
            return {"diversity": 0.0, "novelty": 0.0, "genres_covered": 0}
        rows = [self._row[r.movie_id] for r in recs]
        sub = self._content_raw[np.ix_(rows, rows)]
        n = len(rows)
        diversity = float(1.0 - (sub.sum() / (n * (n - 1)))) if n > 1 else 0.0
        pop = self.counts.loc[[r.movie_id for r in recs]].to_numpy() / self.n_users
        covered = {g for r in recs for g in r.genres.split("|")}
        return {
            "diversity": diversity,
            "novelty": float(np.mean(-np.log2(pop))),
            "genres_covered": len(covered),
        }


def rec_table(recs: list[Rec]) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Title": [r.title for r in recs],
            "Score": [round(r.score, 3) for r in recs],
            "Because you liked": [r.because for r in recs],
            "Genres": [r.genres.replace("|", ", ") for r in recs],
        }
    )


# --------------------------------------------------------------------------- EDA
def rating_distribution(ratings: pd.DataFrame) -> pd.Series:
    return ratings["rating"].value_counts().sort_index()


def top_genres(movies: pd.DataFrame, n: int = 12) -> pd.Series:
    g = movies["genres"].str.split("|").explode()
    return g[g != "(no genres listed)"].value_counts().head(n)
