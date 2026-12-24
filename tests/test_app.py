"""End-to-end check of the staff screen with Streamlit's AppTest (no browser needed)."""
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app" / "streamlit_app.py")


def run_link(link):
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.text_input[0].input(link).run()
    at.button[0].click().run()
    return at


@pytest.mark.parametrize("link,expected", [
    ("https://admin.bookinq.com/extranet", "PHISHING"),
    ("https://admin.booking.com/hotel/hoteladmin/", "SAFE"),
    ("https://booking-guestreview.com/login", "CHECK FIRST"),
    ("https://www.google.com", "CHECK FIRST"),
])
def test_link_tab_shows_verdict_reasons_and_actions(link, expected):
    at = run_link(link)
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert f">{expected}</div>" in html
    texts = [m.value for m in at.markdown]
    assert any(t.startswith("✔ ") for t in texts)        # a safe action is always shown


# ---------------- Week 5: website record tab with the integrity-checked model
MODEL = Path(__file__).resolve().parents[1] / "models" / "lepd_guard.joblib"


@pytest.mark.skipif(not MODEL.exists(), reason="model not trained (python scripts/train_lepd.py)")
def test_record_tab_gives_a_verdict_with_the_checked_model():
    at = AppTest.from_file(APP, default_timeout=60).run()
    btn = [b for b in at.button if b.label == "Check website record"][0]
    btn.click().run()
    assert not at.exception
    html = " ".join(m.value for m in at.markdown)
    assert any(f">{lab}</div>" in html for lab in ("SAFE", "CHECK FIRST", "PHISHING"))
    assert not any("model file has changed" in w.value for w in at.warning)


def test_caution_level_is_not_editable_by_staff():
    at = AppTest.from_file(APP, default_timeout=60).run()
    assert [s.label for s in at.sidebar.selectbox] == ["Your role"]   # only the role can be chosen on screen
