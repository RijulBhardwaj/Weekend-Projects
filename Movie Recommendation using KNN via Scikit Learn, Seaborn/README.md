# Movie Night (movie recommendations with item-based KNN)

## Problem
"What should I watch next?" Pick movies you liked, optionally narrow by genre or release year, and get ranked
suggestions with the reason for each ("because you liked X"). A "similar to one movie" mode is included.

## How it works
- Data: MovieLens **ml-latest-small** (100,836 ratings, 9,742 movies, 610 users) from GroupLens. It is **not committed** (licence); the app downloads it at runtime into `data_cache/` (gitignored). Sources, tried in order with a 45 s timeout and row-count validation: `files.grouplens.org`, then the Hugging Face mirror `johnidouglas/movie_lens_small_latest`. If all fail, the page shows a clear error.
- Matrix: sparse item x user, ratings mean-centered per user (adjusted cosine), movies with at least 20 ratings (1,297 movies).
- Model: `sklearn.neighbors.NearestNeighbors` (cosine, brute force), 200 neighbours per movie.
- Recommending: each liked movie votes for its neighbours; score = summed similarity divided by number of liked movies; "because you liked" is the liked movie with the highest similarity to that suggestion.

## Sanity check (top 10 for Toy Story (1995))
Toy Story 2, Aladdin, Toy Story 3, Wallace & Gromit: The Wrong Trousers, The Incredibles, Finding Nemo, Blazing Saddles, Back to the Future, Babe, The Lion King.
No accuracy metric is reported: this is a similarity recommender and was only checked by inspection and unit tests.
Limitations: a small, old, self-selected dataset; no cold start for movies under 20 ratings; no personalisation beyond the picks.

## Run
From the repository root: `pip install -r requirements.txt && streamlit run streamlit_app.py`, then open Movie Night.
CLI: `python "Movie Recommendation using KNN via Scikit Learn, Seaborn/main.py" "Toy Story (1995)" -k 10`.
Code: `weekend_apps/movies.py`, `pages/movie_night.py`, `tests/test_movies.py`.
