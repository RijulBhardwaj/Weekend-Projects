"""Weekend Projects hub: multipage Streamlit app (run: streamlit run streamlit_app.py)."""

import streamlit as st

st.set_page_config(page_title="Weekend Projects", page_icon=":toolbox:", layout="wide")


def home():
    st.title("Weekend Projects")
    st.write("Small ML tools, each one solving a concrete everyday problem. Pick one to start.")
    c1, c2, c3 = st.columns(3)
    with c1, st.container(border=True):
        st.subheader("Scam Shield")
        st.write(
            "Got a suspicious text? Get a spam probability, the exact words that tipped the model, "
            "and plain red flags (links, phone numbers, prize or urgent wording). "
            "Score a whole CSV of messages at once."
        )
        st.page_link(scam_page, label="Open Scam Shield")
    with c2, st.container(border=True):
        st.subheader("Movie Night")
        st.write(
            "Never sure what to watch? Pick movies you liked, optionally filter by genre or year, and get "
            "recommendations with the reason for each. Real MovieLens ratings."
        )
        st.page_link(movie_page, label="Open Movie Night")
    with c3, st.container(border=True):
        st.subheader("Photo Studio")
        st.write(
            "Rescue a dull phone photo, turn a snapshot of a receipt or notes into a clean flat scan, "
            "or add a sketch, cartoon or vintage look with an intensity slider."
        )
        st.page_link(photo_page, label="Open Photo Studio")


home_page = st.Page(home, title="Home", default=True)
scam_page = st.Page("views/scam_shield.py", title="Scam Shield", url_path="scam-shield")
movie_page = st.Page("views/movie_night.py", title="Movie Night", url_path="movie-night")
photo_page = st.Page("views/photo_studio.py", title="Photo Studio", url_path="photo-studio")
st.navigation([home_page, scam_page, movie_page, photo_page]).run()
