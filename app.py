import streamlit as st
import time
from agents import build_reader_agent, build_search_agent, writer_chain, critic_chain

# ── Config ─────────────────────────────
st.set_page_config(page_title="ResearchMind", page_icon="🔬", layout="wide")

# ── Minimal Styling ────────────────────
st.markdown("""
<style>
body { background-color: #0e1117; color: white; }

.stTextInput input {
    background-color: #1e1e2f;
    color: white;
    border-radius: 8px;
}

.stButton button {
    background: #ff8c32;
    color: white;
    border-radius: 8px;
    font-weight: 600;
}

.box {
    background: #1a1c24;
    padding: 15px;
    border-radius: 10px;
    margin-bottom: 10px;
}
</style>
""", unsafe_allow_html=True)

# ── Title ──────────────────────────────
st.title("🔬 ResearchMind")
st.caption("Multi-Agent AI Research System")

# ── Input ──────────────────────────────
topic = st.text_input("Enter Topic")

if "state" not in st.session_state:
    st.session_state.state = {}

# ── Run Button ─────────────────────────
if st.button("Run Research"):

    if not topic:
        st.warning("Enter a topic first")
        st.stop()

    state = {}

    # Step 1 ─ Search
    with st.spinner("🔍 Searching..."):
        agent = build_search_agent()
        res = agent.invoke({
            "messages": [("user", f"Find detailed info about: {topic}")]
        })
        state["search"] = res["messages"][-1].content

    # Step 2 ─ Reader
    with st.spinner("📄 Reading sources..."):
        agent = build_reader_agent()
        res = agent.invoke({
            "messages": [("user",
                f"Pick best URL and extract info:\n{state['search'][:800]}"
            )]
        })
        state["reader"] = res["messages"][-1].content

    # Step 3 ─ Writer
    with st.spinner("✍️ Writing report..."):
        combined = f"{state['search']}\n\n{state['reader']}"
        state["writer"] = writer_chain.invoke({
            "topic": topic,
            "research": combined
        })

    # Step 4 ─ Critic
    with st.spinner("🧐 Reviewing..."):
        state["critic"] = critic_chain.invoke({
            "report": state["writer"]
        })

    st.session_state.state = state

# ── Output ─────────────────────────────
state = st.session_state.state

if state:

    st.subheader("📝 Final Report")
    st.markdown(f"<div class='box'>{state['writer']}</div>", unsafe_allow_html=True)

    st.download_button(
        "Download Report",
        data=state["writer"],
        file_name="report.md"
    )

    st.subheader("🧐 Critic Feedback")
    st.markdown(f"<div class='box'>{state['critic']}</div>", unsafe_allow_html=True)

    with st.expander("🔍 Search Output"):
        st.write(state["search"])

    with st.expander("📄 Scraped Content"):
        st.write(state["reader"])