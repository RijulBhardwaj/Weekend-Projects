"""Movie Night: item-based KNN recommender on MovieLens ml-latest-small.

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
    if len(ratings) != EXPECTED["ratings"] or len(movies) != EXPECTED["movies"] \
            or ratings["userId"].nunique() != EXPECTED["users"]:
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
@dataclass
class Rec:
    movie_id: int
    title: str
    genres: str
    year: float
    score: float
    because: str


class MovieRecommender:
    """Cosine item-item KNN over the user-mean-centered item x user rating matrix."""

    def __init__(self, movies: pd.DataFrame, ratings: pd.DataFrame, min_ratings: int = 20, n_neighbors: int = 200):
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
        self.matrix = csr_matrix((r["centered"].to_numpy(), (rows, cols)), shape=(len(self.item_ids), len(users)))
        self.counts = counts.loc[self.item_ids]
        info = movies.set_index("movieId").loc[self.item_ids]
        self.info = info.assign(year=info["title"].map(release_year))
        k = min(n_neighbors, len(self.item_ids))
        self.nn = NearestNeighbors(n_neighbors=k, metric="cosine", algorithm="brute").fit(self.matrix)
        dist, idx = self.nn.kneighbors(self.matrix)
        self._sim = 1.0 - dist   # (items, k) cosine similarities, self included
        self._idx = idx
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

    def similar(self, title: str, k: int = 10, genres=None, year_range=None) -> list[Rec]:
        return self.recommend([title], k, genres, year_range)

    def recommend(self, liked_titles, k: int = 10, genres=None, year_range=None) -> list[Rec]:
        """Top-k unseen movies. Score = summed similarity to liked movies / number of liked movies."""
        liked = [self.movie_id(t) for t in liked_titles]
        liked_set = set(liked)
        total: dict[int, float] = {}
        best: dict[int, tuple[float, int]] = {}
        for mid in liked:
            row = self._row[mid]
            for j, s in zip(self._idx[row], self._sim[row]):
                cand = int(self.item_ids[j])
                if cand in liked_set or s <= 0:
                    continue
                total[cand] = total.get(cand, 0.0) + float(s)
                if cand not in best or s > best[cand][0]:
                    best[cand] = (float(s), mid)
        ranked = sorted(total, key=total.get, reverse=True)
        out = []
        for cand in ranked:
            if not self._passes(cand, genres, year_range):
                continue
            row = self.info.loc[cand]
            out.append(Rec(cand, row["title"], row["genres"], row["year"], total[cand] / len(liked),
                           self.info.loc[best[cand][1], "title"]))
            if len(out) == k:
                break
        return out


def rec_table(recs: list[Rec]) -> pd.DataFrame:
    return pd.DataFrame({
        "Title": [r.title for r in recs], "Score": [round(r.score, 3) for r in recs],
        "Because you liked": [r.because for r in recs], "Genres": [r.genres.replace("|", ", ") for r in recs],
    })


# --------------------------------------------------------------------------- EDA
def rating_distribution(ratings: pd.DataFrame) -> pd.Series:
    return ratings["rating"].value_counts().sort_index()


def top_genres(movies: pd.DataFrame, n: int = 12) -> pd.Series:
    g = movies["genres"].str.split("|").explode()
    return g[g != "(no genres listed)"].value_counts().head(n)
