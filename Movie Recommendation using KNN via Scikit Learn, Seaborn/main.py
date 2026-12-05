"""CLI: python main.py "Toy Story (1995)" [more liked titles...] [-k 10]."""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from weekend_apps import movies  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description="Hybrid KNN + genre movie recommendations (MovieLens)")
    ap.add_argument("liked", nargs="+", help='exact titles, e.g. "Toy Story (1995)"')
    ap.add_argument("-k", type=int, default=10)
    ap.add_argument("--min-ratings", type=int, default=20)
    ap.add_argument("--alpha", type=float, default=movies.DEFAULT_ALPHA, help="genre-similarity weight 0..1")
    a = ap.parse_args()
    m, r = movies.load_data()
    rec = movies.MovieRecommender(m, r, a.min_ratings)
    try:
        recs = rec.recommend(a.liked, a.k, alpha=a.alpha)
    except KeyError as e:
        sys.exit(f"Unknown title {e}. Titles must match MovieLens exactly, including the year.")
    print(movies.rec_table(recs).to_string(index=False))


if __name__ == "__main__":
    main()
