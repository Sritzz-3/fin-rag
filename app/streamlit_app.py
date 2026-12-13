import os

import requests
import streamlit as st

API_URL = os.getenv("API_URL", "http://localhost:8000")

st.set_page_config(page_title="Ask the Annual Reports", page_icon="📊", layout="wide")
st.title("📊 Ask the Annual Reports")
st.caption("HDFC Bank (FY2024-FY2026) and American Express (2023-2025). "
           "Every number in an answer is checked against the cited page.")

EXAMPLES = [
    "What was HDFC Bank's gross NPA ratio in FY2025?",
    "What was American Express's total billed business in 2025?",
    "How did HDFC Bank's gross NPA ratio change from FY2023 to FY2025?",
    "What was ICICI Bank's gross NPA ratio in FY2025?",
]

with st.sidebar:
    st.header("Try these")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["question"] = ex
    st.markdown("---")
    try:
        h = requests.get(f"{API_URL}/health", timeout=5).json()
        st.success("API connected")
        for company, years in h["reports"].items():
            st.write(f"**{company.upper()}**: {', '.join(map(str, years))}")
    except Exception:
        st.error("API not reachable. Start it with: uvicorn src.api.main:app --port 8000")

question = st.text_input("Your question", key="question",
                         placeholder="e.g. What was HDFC Bank's gross NPA ratio in FY2025?")

if st.button("Ask", type="primary") and question.strip():
    with st.spinner("Searching, reranking, answering and verifying (30-90 s)..."):
        try:
            r = requests.post(f"{API_URL}/ask", json={"question": question}, timeout=900)
            r.raise_for_status()
            data = r.json()
        except Exception as e:
            st.error(f"Request failed: {e}")
            st.stop()

    status = data["status"]
    if status == "ok":
        st.success("Verified answer: every figure was found in the cited pages")
    elif status == "refused":
        st.warning("The documents do not contain the answer")
    elif status == "unverified":
        st.warning("An answer was drafted but could not be verified, so it was withheld")
    elif status == "no_data":
        st.info("No loaded report covers this company or year")

    st.markdown("### " + data["answer"].replace("$", "\\$"))

    searched = ", ".join(f"{t['company'].upper()} {t['year'] or 'all years'}" for t in data["targets"])
    c1, c2, c3 = st.columns(3)
    c1.metric("Time", f"{data['seconds']} s")
    c2.metric("Generation attempts", data["attempts"])
    c3.metric("Searched", searched or "-")

    cited = [s for s in data["sources"] if s["cited"]]
    others = [s for s in data["sources"] if not s["cited"]]
    if cited:
        st.subheader("Cited pages")
        for s in cited:
            with st.expander(f"[{s['n']}] {s['company'].upper()} FY{s['year']} · page {s['page']} ({s['type']})",
                             expanded=True):
                st.text(s["snippet"])
    if others:
        with st.expander(f"Other retrieved chunks ({len(others)})"):
            for s in others:
                st.markdown(f"**[{s['n']}] {s['company'].upper()} FY{s['year']} · page {s['page']} ({s['type']})**")
                st.text(s["snippet"][:300])