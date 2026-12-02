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
