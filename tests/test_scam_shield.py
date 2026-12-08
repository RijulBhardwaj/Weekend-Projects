import numpy as np
import pandas as pd
import pytest

from weekend_apps import scam_shield as ss


@pytest.fixture(scope="module")
def trained():
    return ss.train()


def test_data_loads_with_both_classes():
    df = ss.load_data()
    assert set(df["label"]) == {0, 1} and len(df) > 5000


def test_heldout_metrics_are_strong_and_real(trained):
    m = ss.metrics_at(trained.y_test, trained.p_test, 0.5)
    assert trained.n_test == len(trained.y_test) == len(trained.p_test)
    assert m["precision"] > 0.95 and m["recall"] > 0.9 and m["f1"] > 0.93
    (tn, fp), (fn, tp) = m["confusion"]
    assert tn + fp + fn + tp == trained.n_test


def test_threshold_tradeoff(trained):
    lo = ss.metrics_at(trained.y_test, trained.p_test, 0.1)
    hi = ss.metrics_at(trained.y_test, trained.p_test, 0.9)
    assert lo["recall"] >= hi["recall"]


def test_pr_curve(trained):
    pr = ss.pr_curve(trained.y_test, trained.p_test)
    assert 0.9 < pr["average_precision"] <= 1.0


def test_scores_obvious_cases(trained):
    spam = "URGENT! You have won a £1000 prize. Call 09061701461 now to claim your free cash"
    ham = "Ok see you at the cinema tonight, I'll bring the tickets"
    ps, ph = trained.model.predict_proba([spam, ham])
    assert ps > 0.9 and ph < 0.2


def test_explain_signs_and_highlight(trained):
    text = "WIN a free prize now, call 09061701461"
    contribs = trained.model.explain(text, top_k=5)
    assert contribs and max(c for _, c in contribs) > 0
    out = ss.highlight_html(text + " <b>", contribs)
    assert "<mark" in out and "&lt;b&gt;" in out


def test_red_flags():
    kinds = {
        f["signal"] for f in ss.red_flags("URGENT: claim £500 at www.win-now.com or call 07700900123 today")
    }
    assert {"Link", "Phone number", "Money amount", "Prize / free-offer wording", "Urgency wording"} <= kinds
    assert ss.red_flags("see you at lunch") == []


def test_score_dataframe(trained):
    df = pd.DataFrame({"msg": ["Free entry! Text WIN to 80086 now", "lunch at 1?", None]})
    out = ss.score_dataframe(trained.model, df, "msg", 0.5)
    expected = {"msg", "spam_probability", "verdict", "model_probability", "rule_score", "signals"}
    assert expected <= set(out.columns)
    assert out["verdict"].iloc[0] == "SPAM" and out["verdict"].iloc[1] == "LEGIT"
    assert np.isfinite(out["spam_probability"]).all() and len(out) == 3
