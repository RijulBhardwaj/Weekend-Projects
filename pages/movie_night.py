"""Movie Night page (thin UI over weekend_apps.movies)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import plotly.express as px  # noqa: E402
import streamlit as st  # noqa: E402

from weekend_apps import movies as mv  # noqa: E402


@st.cache_resource(show_spinner="Loading MovieLens and building the similarity index (first run downloads ~1 MB)...")
def get_model():
    m, r = mv.load_data()
    return m, r, mv.MovieRecommender(m, r)


st.title("Movie Night")
st.caption("Tell it what you liked, get what to watch next. Item-based KNN on MovieLens ml-latest-small "
           "(100,836 ratings, 610 users). Only movies with at least 20 ratings are recommendable.")
try:
    movies_df, ratings_df, rec = get_model()
except mv.DatasetUnavailable as e:
    st.error(f"The MovieLens dataset could not be downloaded, so Movie Night is unavailable right now. {e}")
    st.stop()

tab_pick, tab_sim, tab_eda = st.tabs(["Recommend from my favourites", "Similar to one movie", "Explore the data"])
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


with tab_pick:
    liked = st.multiselect("Movies you liked (type to search)", rec.titles(), max_selections=20)
    g, y = filters("pick")
    k = st.slider("How many", 5, 25, 10, key="k_pick")
    if liked:
        show(rec.recommend(liked, k, g, y))
    else:
        st.info("Pick one or more movies above.")

with tab_sim:
    one = st.selectbox("Movie", rec.titles(), index=None, placeholder="Type to search...")
    g2, y2 = filters("sim")
    k2 = st.slider("How many", 5, 25, 10, key="k_sim")
    if one:
        show(rec.similar(one, k2, g2, y2))

with tab_eda:
    c1, c2 = st.columns(2)
    dist = mv.rating_distribution(ratings_df)
    fig = px.bar(x=dist.index.astype(str), y=dist.values, labels={"x": "Rating", "y": "Ratings"},
                 title="Rating distribution")
    c1.plotly_chart(fig, width="stretch")
    tg = mv.top_genres(movies_df)
    fig = px.bar(x=tg.values, y=tg.index, orientation="h", labels={"x": "Movies", "y": ""}, title="Top genres")
    fig.update_yaxes(autorange="reversed")
    c2.plotly_chart(fig, width="stretch")
    st.caption(f"{len(ratings_df):,} ratings, {len(movies_df):,} movies, {ratings_df['userId'].nunique()} users; "
               f"{len(rec.item_ids):,} movies have at least {rec.min_ratings} ratings.")
