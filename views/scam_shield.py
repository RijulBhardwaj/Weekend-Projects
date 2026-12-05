"""Scam Shield page (thin UI over weekend_apps.scam_shield)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import pandas as pd  # noqa: E402
import plotly.graph_objects as go  # noqa: E402
import streamlit as st  # noqa: E402

from weekend_apps import scam_shield as ss  # noqa: E402
from weekend_apps import scam_signals as sg  # noqa: E402

EXAMPLES = {
    "(type your own)": "",
    "Prize scam": "URGENT! You have won a 1 week FREE membership in our 100,000 prize jackpot! Text WIN to 80086 now or visit www.claim-prize.com",
    "Friendly message": "Hey, are we still meeting for dinner at 7? I can pick up the tickets on my way.",
    "UPI refund trap (India)": "Refund of Rs 4,999 is pending. Scan the QR code and enter your UPI PIN to receive the money in your account.",
    "Bank KYC threat (India)": "Dear customer, your SBI account will be blocked today. Update your PAN and KYC at http://sbi-kyc-update.xyz",
    "Hinglish OTP scam": "Aapka account block ho jayega. Apna OTP batao taaki KYC verify ho sake, abhi turant.",
    "Genuine delivery update": "Your Swiggy order #48291 is on the way and will arrive in 20 minutes. Track it in the app.",
    "Genuine bank debit alert": "Rs 3,480.00 spent on HDFC Bank Card XX7713 at AMAZON PAY on 04-Dec-26. Avl Lmt Rs 1,12,000. If not you, report in NetBanking or the app.",
    "Genuine bank OTP": "OTP for txn of INR 2,199.00 at FLIPKART on Axis Bank Card XX9031 is 559021. Valid 5 mins. Do not share with anyone, including bank staff.",
    "Delivery phishing": "Your parcel is held. Pay the 1.99 fee today at http://dhl-redeliver.info or it will be returned. Call 07700900123",
}


SENDERS = {"Genuine bank debit alert": "AX-HDFCBK-S", "Genuine bank OTP": "AD-AXISBK-T"}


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
        st.session_state["sender_text"] = SENDERS.get(choice, "")
    text = st.text_area("Message", key="msg_text", height=110)
    sender = st.text_input("Sender (optional)", key="sender_text", placeholder="e.g. AX-HDFCBK-S or +919876543210",
                           help="The name or number the SMS came from. Banks and couriers send from registered "
                                "headers like AX-HDFCBK-S; scammers usually use ordinary phone numbers. "
                                "A header is weak evidence on its own (it can be imitated).")
    threshold = st.slider(
        "Spam threshold",
        0.05,
        0.95,
        0.5,
        0.05,
        help="Messages with spam probability at or above this are flagged. Lower = catch more, more false alarms.",
    )
    if text.strip():
        p_model = float(trained.model.predict_proba([text])[0])
        rv = sg.rule_score(text, sender)
        prob = sg.combined_probability([p_model], [text], [sender])[0]
        v = ss.verdict(prob, threshold)
        c1, c2, c3 = st.columns(3)
        c1.metric("Scam risk (model + rules)", f"{prob:.1%}")
        c2.metric(
            "Word model alone", f"{p_model:.1%}", help="TF-IDF model trained on English SMS from the 2000s."
        )
        c3.metric(
            "Modern-scam rules",
            f"{rv.score:.1%}",
            help="India-focused UPI/OTP/KYC/delivery patterns and URL checks.",
        )
        (st.error if v == "SPAM" else st.success)(f"Verdict: {v}")
        if sg.mostly_non_english(text):
            st.warning(
                "This message is mostly non-English script. The word model was trained on English only, "
                "so rely on the rule checks below."
            )
        if rv.legit is not None and rv.legit.likely:
            st.success("Looks like a genuine transactional notice: " + "; ".join(rv.legit.reasons)
                       + ". The model score was reduced, and weak scam patterns ignored.")
        elif rv.legit is not None and rv.legit.points >= 2 and rv.legit.blocked_by:
            st.info("Some genuine-notice signs, but not trusted because it " + " and ".join(rv.legit.blocked_by) + ".")
        if sender and not sg.sender_info(sender).dlt:
            st.caption(f"Sender: {sg.sender_info(sender).note}.")
        if rv.signals:
            st.markdown("**Scam patterns found**")
            st.table(
                pd.DataFrame(
                    [
                        {"Pattern": x.name, "Matched text": x.evidence, "Why it matters": x.explain}
                        for x in rv.signals
                    ]
                )
            )
        if rv.urls:
            st.markdown("**Link checks** (heuristics only, no live blocklist lookup)")
            st.table(
                pd.DataFrame(
                    [
                        {
                            "Link": u.url,
                            "Suspicion": f"{u.score:.0%}",
                            "Reasons": "; ".join(u.reasons) or "no concerns found",
                        }
                        for u in rv.urls
                    ]
                )
            )
        contribs = trained.model.explain(text, top_k=8)
        st.markdown("**Why** (red pushes toward spam, green toward legit):")
        st.markdown(ss.highlight_html(text, contribs), unsafe_allow_html=True)
        if contribs:
            cdf = pd.DataFrame(contribs, columns=["token", "contribution"]).sort_values("contribution")
            fig = go.Figure(
                go.Bar(
                    x=cdf["contribution"],
                    y=cdf["token"],
                    orientation="h",
                    marker_color=["#dc2626" if c > 0 else "#16a34a" for c in cdf["contribution"]],
                )
            )
            fig.update_layout(
                height=60 + 28 * len(cdf),
                margin=dict(l=0, r=0, t=10, b=0),
                xaxis_title="coefficient x tf-idf",
            )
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
        default = next(
            (i for i, c in enumerate(source.columns) if str(c).lower() in ("text", "message", "sms", "body")),
            0,
        )
        col = st.selectbox("Text column", list(source.columns), index=default)
        scol = st.selectbox("Sender column (optional)", ["(none)", *source.columns],
                            index=next((i + 1 for i, c in enumerate(source.columns) if str(c).lower() in ("sender", "from", "header")), 0))
        scored = ss.score_dataframe(trained.model, source, col, b_threshold, None if scol == "(none)" else scol)
        st.metric("Flagged as spam", f"{(scored['verdict'] == 'SPAM').sum()} of {len(scored)}")
        st.dataframe(scored, width="stretch")
        st.download_button(
            "Download scored CSV",
            scored.to_csv(index=False).encode("utf-8"),
            "scored_messages.csv",
            "text/csv",
        )

# ---------------------------------------------------------------------- model card
with tab_card:
    st.write(
        f"TF-IDF (word 1-2 grams + character 2-5 grams) into logistic regression. "
        f"Trained on {trained.n_train:,} messages; metrics below are on **{trained.n_test:,} held-out messages** "
        f"never seen in training (stratified 80/20 split, seed {ss.RANDOM_STATE})."
    )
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
        fig = go.Figure(
            go.Heatmap(
                z=z,
                x=["pred legit", "pred spam"],
                y=["true legit", "true spam"],
                text=z,
                texttemplate="%{text}",
                colorscale="Blues",
                showscale=False,
            )
        )
        fig.update_layout(
            title="Confusion matrix", height=320, margin=dict(t=40, b=0), yaxis_autorange="reversed"
        )
        st.plotly_chart(fig, width="stretch")
    with right:
        pr = ss.pr_curve(trained.y_test, trained.p_test)
        fig = go.Figure(go.Scatter(x=pr["recall"], y=pr["precision"], mode="lines"))
        fig.add_trace(
            go.Scatter(
                x=[m["recall"]],
                y=[m["precision"]],
                mode="markers",
                name="chosen threshold",
                marker=dict(size=11, color="#dc2626"),
            )
        )
        fig.update_layout(
            title=f"Precision-recall curve (AP = {pr['average_precision']:.3f})",
            height=320,
            margin=dict(t=40, b=0),
            xaxis_title="Recall",
            yaxis_title="Precision",
            showlegend=False,
        )
        st.plotly_chart(fig, width="stretch")
    st.caption(
        "Caveat: the collection is English SMS from the 2000s (UK/Singapore); modern scams, other languages "
        "and near-duplicate messages across the split can make real-world accuracy lower than shown."
    )
    st.subheader("Modern scams (India-focused, English / Hinglish / Hindi)")
    mod = ss.modern_comparison(get_trained().model, threshold=m_thr)
    st.write(
        f"{mod['n']} hand-written messages (scams and genuine bank, delivery and family notices). "
        "Written by the developer alongside the rules, and the model-damping factor was tuned on this set, "
        "so the *rules* and *combined* rows are optimistic; the *model alone* row is a fair picture of "
        "how the UCI-trained model transfers."
    )
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Scorer": k,
                    "Precision": round(v["precision"], 3),
                    "Recall": round(v["recall"], 3),
                    "F1": round(v["f1"], 3),
                    "False alarms": v["confusion"][0][1],
                    "Missed scams": v["confusion"][1][0],
                }
                for k, v in mod.items()
                if k != "n"
            ]
        ),
        hide_index=True,
        width="stretch",
    )
