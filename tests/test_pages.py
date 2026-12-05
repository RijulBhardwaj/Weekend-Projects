from pathlib import Path

import streamlit as st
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
    assert {"Scam Shield", "Movie Night", "Photo Studio"} <= set(names)


def test_scam_shield_page_interaction():
    at = _run("views/scam_shield.py")
    at.selectbox[0].select("Prize scam").run()
    assert not at.exception
    probs = [m.value for m in at.metric if m.label.startswith("Scam risk")]
    assert probs and float(probs[0].rstrip("%")) > 80
    assert any("SPAM" in e.value for e in at.error)


def test_scam_shield_modern_india_example_shows_patterns_and_links():
    at = _run("views/scam_shield.py")
    at.selectbox[0].select("UPI refund trap (India)").run()
    assert not at.exception
    assert any("SPAM" in e.value for e in at.error)
    at.selectbox[0].select("Bank KYC threat (India)").run()
    assert not at.exception and len(at.table) >= 2  # pattern table + link-check table
    at.selectbox[0].select("Genuine delivery update").run()
    assert not at.exception and any("LEGIT" in e.value for e in at.success)


def test_scam_shield_genuine_bank_alert_with_sender_is_legit():
    at = _run("views/scam_shield.py")
    at.selectbox[0].select("Genuine bank debit alert").run()
    assert not at.exception
    assert at.text_input[0].value == "AX-HDFCBK-S"
    assert any("LEGIT" in e.value for e in at.success)
    assert any("genuine transactional notice" in e.value for e in at.success)


def test_scam_shield_hinglish_example_flags_otp():
    at = _run("views/scam_shield.py")
    at.selectbox[0].select("Hinglish OTP scam").run()
    assert not at.exception and any("SPAM" in e.value for e in at.error)


def test_scam_shield_batch_sample_persists():
    at = _run("views/scam_shield.py")
    next(b for b in at.button if "random" in b.label).click().run()
    assert not at.exception
    assert "sample_df" in at.session_state
    first = at.session_state["sample_df"].copy()
    at.slider[1].set_value(0.3).run()  # rerun must not resample
    assert not at.exception
    assert at.session_state["sample_df"].equals(first)


def test_photo_studio_page_interaction():
    at = _run("views/photo_studio.py")
    at.selectbox[0].select("Receipt on a desk").run()
    assert not at.exception
    assert any("outline detected" in s.value for s in at.success)
    at.selectbox[1].select("Cartoon").run()
    assert not at.exception


def test_movie_night_page_interaction(tmp_path, monkeypatch):
    from tests.test_movies import make_synthetic
    from weekend_apps import movies as mv

    st.cache_resource.clear()
    d, _, _ = make_synthetic(tmp_path)
    monkeypatch.setattr(mv, "DATA_DIR", d)
    at = _run("views/movie_night.py")
    at.multiselect[0].select("A0 (1990)").run()
    assert not at.exception
    assert len(at.dataframe) >= 1 and at.dataframe[0].value.iloc[0]["Title"].startswith("A")
    at.selectbox[0].select("B0 (2000)").run()
    assert not at.exception


def test_movie_night_cold_start_and_eval(tmp_path, monkeypatch):
    from tests.test_movies import make_synthetic
    from weekend_apps import movies as mv

    st.cache_resource.clear()
    st.cache_data.clear()
    d, _, _ = make_synthetic(tmp_path)
    monkeypatch.setattr(mv, "DATA_DIR", d)
    at = _run("views/movie_night.py")
    at.multiselect[2].select("Romance").run()  # "Start from genres" tab
    assert not at.exception
    assert any(m.label == "Genres covered" for m in at.metric)
    next(b for b in at.button if "offline evaluation" in b.label).click().run()
    assert not at.exception and "eval_df" in at.session_state
    assert "Popularity" in set(at.session_state["eval_df"]["Method"])


def test_photo_studio_background_tab():
    at = _run("views/photo_studio.py")
    at.selectbox[0].select("Product on a plain backdrop").run()
    assert not at.exception


def test_no_legacy_pages_dir_so_cold_deep_links_resolve():
    """A root-level `pages/` dir makes Streamlit's first run answer 'Page not found' for /movie-night."""
    assert not (ROOT / "pages").exists()


def test_movie_night_shows_error_when_all_sources_fail(tmp_path, monkeypatch):
    import requests

    from weekend_apps import movies as mv

    st.cache_resource.clear()
    monkeypatch.setattr(mv, "DATA_DIR", tmp_path / "none")
    monkeypatch.setattr(requests, "get", lambda *a, **k: (_ for _ in ()).throw(requests.ConnectionError("x")))
    at = AppTest.from_file(str(ROOT / "views/movie_night.py"), default_timeout=TIMEOUT).run()
    assert not at.exception and any("could not be downloaded" in e.value for e in at.error)


def test_cache_cleared_after_movie_tests():
    st.cache_resource.clear()
