"""Scam Shield page (thin UI over weekend_apps.scam_shield)."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from weekend_apps import scam_shield as ss  # noqa: E402

EXAMPLES = {
    "(type your own)": "",
    "Prize scam": "URGENT! You have won a 1 week FREE membership in our 100,000 prize jackpot! Text WIN to 80086 now or visit www.claim-prize.com",
    "Friendly message": "Hey, are we still meeting for dinner at 7? I can pick up the tickets on my way.",
    "Delivery phishing": "Your parcel is held. Pay the 1.99 fee today at http://dhl-redeliver.info or it will be returned. Call 07700900123",
}


@st.cache_resource(show_spinner="Training the model on the UCI SMS Spam Collection...")
def get_trained() -> ss.Trained:
    return ss.train()


@st.cache_data
def get_dataset() -> pd.DataFrame:
    return ss.load_data()


st.title("Scam Shield")
st.caption("Paste a suspicious SMS and see why it looks like spam, or score a whole file of messages.")
trained = get_trained()
tab_one, tab_batch, tab_card = st.tabs(["Check a message", "Batch (CSV)", "Model card"])

# ------------------------------------------------------------------ single message
with tab_one:
    choice = st.selectbox("Start from an example", list(EXAMPLES))
    if st.session_state.get("_ex_choice") != choice:
        st.session_state["_ex_choice"] = choice
        st.session_state["msg_text"] = EXAMPLES[choice]
    text = st.text_area("Message", key="msg_text", height=110)
    threshold = st.slider("Spam threshold", 0.05, 0.95, 0.5, 0.05,
                          help="Messages with spam probability at or above this are flagged. Lower = catch more, more false alarms.")
    if text.strip():
        prob = float(trained.model.predict_proba([text])[0])
        v = ss.verdict(prob, threshold)
        c1, c2 = st.columns(2)
        c1.metric("Spam probability", f"{prob:.1%}")
        (c2.error if v == "SPAM" else c2.success)(f"Verdict: {v}")
        contribs = trained.model.explain(text, top_k=8)
        st.markdown("**Why** (red pushes toward spam, green toward legit):")
        st.markdown(ss.highlight_html(text, contribs), unsafe_allow_html=True)
        if contribs:
            cdf = pd.DataFrame(contribs, columns=["token", "contribution"]).sort_values("contribution")
            fig = go.Figure(go.Bar(x=cdf["contribution"], y=cdf["token"], orientation="h",
                                   marker_color=["#dc2626" if c > 0 else "#16a34a" for c in cdf["contribution"]]))
            fig.update_layout(height=60 + 28 * len(cdf), margin=dict(l=0, r=0, t=10, b=0),
                              xaxis_title="coefficient x tf-idf")
            st.plotly_chart(fig, width="stretch")
        flags = ss.red_flags(text)
        st.markdown("**Red flags (simple rules, independent of the model)**")
        if flags:
            st.table(pd.DataFrame(flags))
        else:
            st.write("None of the rule checks fired (links, phone numbers, money, prize or urgent wording).")
    else:
        st.info("Enter a message or pick an example.")

# ------------------------------------------------------------------------- batch
with tab_batch:
    st.write("Upload a CSV with a column of message texts, or try a random sample from the dataset.")
    b_threshold = st.slider("Spam threshold", 0.05, 0.95, 0.5, 0.05, key="batch_thr")
    up = st.file_uploader("CSV file", type="csv")
    if st.button("Load a random 15-message sample"):
        st.session_state["sample_df"] = get_dataset().sample(15)[["text"]].reset_index(drop=True)
    source = None
    if up is not None:
        source = pd.read_csv(up)
    elif "sample_df" in st.session_state:
        source = st.session_state["sample_df"]
    if source is not None and len(source.columns):
        default = next((i for i, c in enumerate(source.columns) if str(c).lower() in ("text", "message", "sms", "body")), 0)
        col = st.selectbox("Text column", list(source.columns), index=default)
        scored = ss.score_dataframe(trained.model, source, col, b_threshold)
        st.metric("Flagged as spam", f"{(scored['verdict'] == 'SPAM').sum()} of {len(scored)}")
        st.dataframe(scored, width="stretch")
        st.download_button("Download scored CSV", scored.to_csv(index=False).encode("utf-8"),
                           "scored_messages.csv", "text/csv")

# ---------------------------------------------------------------------- model card
with tab_card:
    st.write(f"TF-IDF (word 1-2 grams + character 2-5 grams) into logistic regression. "
             f"Trained on {trained.n_train:,} messages; metrics below are on **{trained.n_test:,} held-out messages** "
             f"never seen in training (stratified 80/20 split, seed {ss.RANDOM_STATE}).")
    m_thr = st.slider("Threshold for metrics", 0.05, 0.95, 0.5, 0.05, key="card_thr")
    m = ss.metrics_at(trained.y_test, trained.p_test, m_thr)
    a, b, c, d = st.columns(4)
    a.metric("Precision", f"{m['precision']:.3f}")
    b.metric("Recall", f"{m['recall']:.3f}")
    c.metric("F1", f"{m['f1']:.3f}")
    d.metric("Accuracy", f"{m['accuracy']:.3f}")
    left, right = st.columns(2)
    with left:
        z = m["confusion"]
        fig = go.Figure(go.Heatmap(z=z, x=["pred legit", "pred spam"], y=["true legit", "true spam"],
                                   text=z, texttemplate="%{text}", colorscale="Blues", showscale=False))
        fig.update_layout(title="Confusion matrix", height=320, margin=dict(t=40, b=0), yaxis_autorange="reversed")
        st.plotly_chart(fig, width="stretch")
    with right:
        pr = ss.pr_curve(trained.y_test, trained.p_test)
        fig = go.Figure(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines"))
        fig.add_trace(go.Scatter(x=[m["recall"]], y=[m["precision"]], mode="markers", name="chosen threshold",
                                 marker=dict(size=11, color="#dc2626")))
        fig.update_layout(title=f"Precision-recall curve (AP = {pr['average_precision']:.3f})", height=320,
                          margin=dict(t=40, b=0), xaxis_title="Recall", yaxis_title="Precision", showlegend=False)
        st.plotly_chart(fig, width="stretch")
    st.caption("Caveat: the collection is English SMS from the 2000s (UK/Singapore); modern scams, other languages "
               "and near-duplicate messages across the split can make real-world accuracy lower than shown.")
