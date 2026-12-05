"""Movie Night page (thin UI over weekend_apps.movies)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from weekend_apps import movie_eval as mev  # noqa: E402
from weekend_apps import movies as mv  # noqa: E402


@st.cache_resource(
    show_spinner="Loading MovieLens and building the similarity index (first run downloads ~1 MB)..."
)
def get_model():
    m, r = mv.load_data()
    return m, r, mv.MovieRecommender(m, r)


st.title("Movie Night")
st.caption(
    "Tell it what you liked, get what to watch next. Hybrid recommender (what similar viewers rated + genre "
    "similarity) on MovieLens ml-latest-small (100,836 ratings, 610 users). Only movies with at least "
    "20 ratings are recommendable. No favourites yet? Use the genre tab."
)
try:
    movies_df, ratings_df, rec = get_model()
except mv.DatasetUnavailable as e:
    st.error(f"The MovieLens dataset could not be downloaded, so Movie Night is unavailable right now. {e}")
    st.stop()

tab_pick, tab_cold, tab_sim, tab_eval, tab_eda = st.tabs(
    [
        "Recommend from my favourites",
        "Start from genres",
        "Similar to one movie",
        "How good is it?",
        "Explore the data",
    ]
)
years = rec.info["year"].dropna()
ymin, ymax = int(years.min()), int(years.max())


def filters(key):
    c1, c2 = st.columns(2)
    g = c1.multiselect("Only these genres (optional)", rec.genres(), key=f"g_{key}")
    y = c2.slider("Release year", ymin, ymax, (ymin, ymax), key=f"y_{key}")
    return g, (None if y == (ymin, ymax) else y)


def show(recs):
    if not recs:
        st.warning("Nothing matched. Loosen the filters.")
        return
    st.dataframe(mv.rec_table(recs), width="stretch", hide_index=True)
    met = rec.list_metrics(recs)
    a, b, c = st.columns(3)
    a.metric(
        "Variety (genre diversity)",
        f"{met['diversity']:.2f}",
        help="0 = all the same genres, 1 = nothing in common",
    )
    b.metric(
        "Novelty",
        f"{met['novelty']:.2f}",
        help="Average -log2 of the share of users who rated each movie. Higher = less mainstream.",
    )
    c.metric("Genres covered", met["genres_covered"])


@st.cache_data(show_spinner="Running the offline evaluation (about 5-20 s)...")
def run_eval(_movies, _ratings):
    return mev.evaluate(_movies, _ratings, alphas=(0.0, mv.DEFAULT_ALPHA, 0.3, 1.0))


with tab_pick:
    liked = st.multiselect("Movies you liked (type to search)", rec.titles(), max_selections=20)
    g, y = filters("pick")
    k = st.slider("How many", 5, 25, 10, key="k_pick")
    c1, c2 = st.columns(2)
    alpha = c1.slider(
        "Genre similarity vs. what similar viewers rated",
        0.0,
        1.0,
        mv.DEFAULT_ALPHA,
        0.05,
        help="0 = only viewer-rating similarity. Higher mixes in shared genres (helps rare films).",
    )
    div = c2.slider(
        "Variety", 0.0, 1.0, 0.0, 0.1, help="Higher spreads the list over more genres (MMR re-ranking)."
    )
    if liked:
        show(rec.recommend(liked, k, g, y, alpha=alpha, diversity=div))
    else:
        st.info("Pick one or more movies above.")

with tab_cold:
    st.write(
        "New here? Choose genres you enjoy. You get the best-rated popular movies in them (Bayesian average, "
        "so a film with a handful of votes cannot top a proven classic)."
    )
    picks = st.multiselect("Genres you enjoy", rec.genres(), key="cold_genres")
    cy = st.slider("Release year", ymin, ymax, (ymin, ymax), key="y_cold")
    ck = st.slider("How many", 5, 25, 10, key="k_cold")
    if picks:
        show(rec.from_genres(picks, ck, None if cy == (ymin, ymax) else cy))
    else:
        st.info("Pick one or more genres above.")

with tab_sim:
    one = st.selectbox("Movie", rec.titles(), index=None, placeholder="Type to search...")
    g2, y2 = filters("sim")
    k2 = st.slider("How many", 5, 25, 10, key="k_sim")
    if one:
        show(rec.similar(one, k2, g2, y2))

with tab_eval:
    st.write(
        "Offline test: each user's ratings are split 80/20 at random. The model sees only the 80%. For each "
        "user we recommend 10 unseen movies and check how many of their held-out movies rated 4 stars or "
        "more appear (precision@10 = hits/10, recall@10 = hits / held-out liked movies)."
    )
    if st.button("Run the offline evaluation"):
        st.session_state["eval_df"] = run_eval(movies_df, ratings_df)
    if "eval_df" in st.session_state:
        edf = st.session_state["eval_df"]
        st.dataframe(edf.round(4), hide_index=True, width="stretch")
        st.caption(
            f"{int(edf['Users'].iloc[0])} users, one random split (seed 42). Popularity (always suggest the "
            "most-rated unseen movies) is a hard baseline on this small dataset; differences between "
            "methods of about 0.01 are within split-to-split noise. Diversity = genre dissimilarity, "
            "Novelty = average -log2(popularity), Coverage = share of the catalog ever recommended."
        )

with tab_eda:
    c1, c2 = st.columns(2)
    dist = mv.rating_distribution(ratings_df)
    fig = px.bar(
        x=dist.index.astype(str),
        y=dist.values,
        labels={"x": "Rating", "y": "Ratings"},
        title="Rating distribution",
    )
    c1.plotly_chart(fig, width="stretch")
    tg = mv.top_genres(movies_df)
    fig = px.bar(
        x=tg.values, y=tg.index, orientation="h", labels={"x": "Movies", "y": ""}, title="Top genres"
    )
    fig.update_yaxes(autorange="reversed")
    c2.plotly_chart(fig, width="stretch")
    st.caption(
        f"{len(ratings_df):,} ratings, {len(movies_df):,} movies, {ratings_df['userId'].nunique()} users; "
        f"{len(rec.item_ids):,} movies have at least {rec.min_ratings} ratings."
    )
