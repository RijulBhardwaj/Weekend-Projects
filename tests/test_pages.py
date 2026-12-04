from pathlib import Path

from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).resolve().parent.parent
TIMEOUT = 120


def _run(rel):
    at = AppTest.from_file(str(ROOT / rel), default_timeout=TIMEOUT).run()
    assert not at.exception, [e.value for e in at.exception]
    return at


def test_hub_loads_and_lists_tools():
    at = _run("streamlit_app.py")
    names = [s.value for s in at.subheader]
    assert "Scam Shield" in names and "Photo Studio" in names


def test_scam_shield_page_interaction():
    at = _run("pages/scam_shield.py")
    at.selectbox[0].select("Prize scam").run()
    assert not at.exception
    probs = [m.value for m in at.metric if m.label == "Spam probability"]
    assert probs and float(probs[0].rstrip("%")) > 80
    assert any("SPAM" in e.value for e in at.error)


def test_scam_shield_batch_sample_persists():
    at = _run("pages/scam_shield.py")
    next(b for b in at.button if "random" in b.label).click().run()
    assert not at.exception
    assert "sample_df" in at.session_state
    first = at.session_state["sample_df"].copy()
    at.slider[1].set_value(0.3).run()           # rerun must not resample
    assert not at.exception
    assert at.session_state["sample_df"].equals(first)


def test_photo_studio_page_interaction():
    at = _run("pages/photo_studio.py")
    at.selectbox[0].select("Receipt on a desk").run()
    assert not at.exception
    assert any("outline detected" in s.value for s in at.success)
    at.selectbox[1].select("Cartoon").run()
    assert not at.exception
