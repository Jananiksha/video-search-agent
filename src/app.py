"""Demo page: ask live (bring your own Groq key) or browse the saved evaluation answers."""
import json
import sys
from pathlib import Path

import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent))
import agent  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
DB = str(ROOT / "db" / "pred.sqlite")
RESULTS = ROOT / "results" / "eval_openai_gpt-oss-120b.json"

EXAMPLES = [
    "How many people are in MOT17-09-FRCNN between 5 and 10 seconds?",
    "When does the first new person step into zone_centre of MOT17-09-FRCNN after 10 seconds?",
    "How long is the person who stays on screen the longest in MOT17-10-FRCNN?",
    "How many people are in the right zone of MOT17-10-FRCNN?",
]

st.set_page_config(page_title="Video Search Agent", layout="wide")
st.title("Video Search Agent")
st.caption("Ask about the people in three MOT17 pedestrian videos. Answers come from tracker output, "
           "which is approximate: counts are often off by several people.")

tab_live, tab_saved = st.tabs(["Ask a question", "Saved evaluation answers"])

with tab_live:
    key = st.text_input("Your Groq API key (free at console.groq.com; this app does not save it)",
                        type="password")
    example = st.selectbox("Example questions", [""] + EXAMPLES)
    question = st.text_input("Question", value=example)
    if st.button("Ask") and question:
        if not key:
            st.warning("Paste a Groq key to ask live, or browse the saved answers tab.")
        else:
            with st.spinner("Thinking..."):
                try:
                    out = agent.ask(question, db=DB, api_key=key.strip())
                except Exception as e:
                    st.error(f"{type(e).__name__}: {str(e).replace(key, '***')[:300]}")
                else:
                    st.markdown(f"**Answer:** {out['answer']}")
                    with st.expander("Tool calls the agent made"):
                        st.json(out["calls"])

with tab_saved:
    if not RESULTS.exists():
        st.info("No saved evaluation results found.")
    else:
        rows = [r for r in json.loads(RESULTS.read_text()) if r["verdict"] != "api_error"]
        scored = [r for r in rows if r["kind"] != "refuse"]
        count = lambda v: sum(r["verdict"] == v for r in scored)
        st.write(f"Saved run, not live. {len(scored)} answerable questions: {count('correct')} correct, "
                 f"{count('tracker_error')} wrong because of the tracker, {count('agent_error')} wrong because of the agent.")
        choice = st.radio("Show", ["all", "correct", "tracker_error", "agent_error"], horizontal=True)
        for r in rows:
            if choice != "all" and r["verdict"] != choice:
                continue
            with st.expander(f"[{r['verdict']}] {r['q']}"):
                st.markdown(f"**Agent answer:** {r['answer']}")
                if r["kind"] != "refuse":
                    st.write(f"Truth (from ground-truth tracks): {r['gt']}   |   Tracker data says: {r['pred']}")
                st.json(r["calls"])