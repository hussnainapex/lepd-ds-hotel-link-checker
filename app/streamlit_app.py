"""LEPD-DS Hotel Link Checker: staff screen (Week 3 MVP).
Run from the repository root:  streamlit run app/streamlit_app.py"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import joblib  # noqa: E402
import pandas as pd  # noqa: E402
import streamlit as st  # noqa: E402

from lepd.features import FEATURES  # noqa: E402
from lepd.lookalike import check, load_trusted  # noqa: E402
from lepd.report_log import append, read  # noqa: E402
from lepd.verdict import combine  # noqa: E402

SETTINGS = json.loads((ROOT / "config" / "settings.json").read_text(encoding="utf-8"))
LOG = ROOT / SETTINGS["report_log_path"]
MODEL = ROOT / "models" / "phishnet_guard.joblib"
RECORDS = ROOT / "results" / "demo_test_records.csv"
COLOURS = {"SAFE": "#1e7b34", "CHECK FIRST": "#b26a00", "PHISHING": "#b00020"}

st.set_page_config(page_title="Hotel Link Checker", page_icon="🔒", layout="centered")


@st.cache_resource
def get_guard():
    return joblib.load(MODEL) if MODEL.exists() else None


@st.cache_data
def get_records():
    return pd.read_csv(RECORDS) if RECORDS.exists() else None


def show(verdict, link_text: str, risk_name: str, role: str, key: str):
    c = COLOURS[verdict.label]
    st.markdown(f"<div style='padding:14px;border-radius:8px;background:{c};color:white;font-size:26px;"
                f"font-weight:700;text-align:center'>{verdict.label}</div>", unsafe_allow_html=True)
    st.subheader("Why")
    for r in verdict.reasons:
        st.write("• " + r)
    st.subheader("What to do now")
    for a in verdict.actions:
        st.write("✔ " + a)
    with st.expander("Details of the checks"):
        st.json(verdict.sources)
    if verdict.label != "SAFE" and st.button("Report to IT", key=key, type="primary"):
        append(LOG, link_text, verdict, risk_name, role, SETTINGS["max_link_length"])
        st.success("Saved to the report log. The manager can see it on the Report log tab.")


st.title("🔒 Hotel Link Checker")
st.caption("Paste a link from an email or message. You get SAFE, CHECK FIRST or PHISHING, the reasons and what to do.")

with st.sidebar:
    st.header("Settings")
    risk_name = st.selectbox("Caution level (set by the manager)", list(SETTINGS["risk_levels"]),
                             index=list(SETTINGS["risk_levels"]).index(SETTINGS["default_risk_level"]))
    alpha = SETTINGS["risk_levels"][risk_name]
    st.caption(f"Website check risk level α = {alpha:.0%}: at most about {alpha:.0%} of phishing websites shown as SAFE.")
    role = st.selectbox("Your role", ["front desk", "reservations", "accounts", "manager"])
    with st.expander("Hotel trusted list"):
        for d, n in load_trusted().items():
            st.write(f"{n}: `{d}`")

tab_link, tab_record, tab_log = st.tabs(["Check a link", "Check a website record (test data)", "Report log"])

with tab_link:
    link = st.text_input("Link", placeholder="https://...", max_chars=SETTINGS["max_link_length"])
    if st.button("Check link") and link.strip():
        st.session_state["link_result"] = (link, combine(link_result=check(link)))
    if "link_result" in st.session_state:
        text, v = st.session_state["link_result"]
        show(v, text, risk_name, role, "rep_link")

with tab_record:
    guard, recs = get_guard(), get_records()
    if guard is None or recs is None:
        st.warning("Model not trained yet. Run: python scripts/train.py")
    else:
        st.write("Websites from the held-out test set (never used for training). Each record has the 30 warning signs.")
        rid = st.number_input("Record number", min_value=0, max_value=len(recs) - 1, value=0, step=1)
        rec = recs.iloc[int(rid)]
        if st.button("Check website record"):
            labels, p = guard.verdicts(rec[FEATURES].to_frame().T.astype(int), alpha)
            st.session_state["rec_result"] = (int(rid), combine(guard_label=labels[0], record=rec[FEATURES].to_dict(), p_phish=float(p[0])))
        if "rec_result" in st.session_state:
            rid_done, v = st.session_state["rec_result"]
            show(v, f"test record {rid_done}", risk_name, role, "rep_rec")
            with st.expander("Known answer (for testing only)"):
                st.write("Phishing" if int(recs.iloc[rid_done]["is_phishing"]) == 1 else "Legitimate")

with tab_log:
    rows = read(LOG)
    st.write(f"{len(rows)} reported case(s).")
    if rows:
        df = pd.DataFrame(rows)
        st.dataframe(df, use_container_width=True)
        st.download_button("Download log (CSV)", df.to_csv(index=False).encode("utf-8"), "report_log.csv", "text/csv")
