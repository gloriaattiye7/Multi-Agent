"""
Enhanced Streamlit UI for Multi-Agent Support
"""

import streamlit as st
import requests
import plotly.graph_objects as go
import pandas as pd
import os
import subprocess
import sys
from config import settings

API_URL = settings.API_URL
API_KEY = settings.API_KEY
EVAL_SCRIPT = settings.PROJECT_ROOT / "evals" / "run_golden_set.py"

st.set_page_config(
    page_title="🤖 Multi-Agent Support Dashboard",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded"
)

st.markdown("""
<style>
    .main-header {
        font-size: 2.8rem;
        font-weight: 800;
        background: linear-gradient(90deg, #1f77b4, #2ca02c);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        margin-bottom: 0.5rem;
    }
    .sub-header {
        font-size: 1.3rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .metric-card {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1);
        margin-bottom: 1rem;
        border-left: 5px solid #1f77b4;
    }
    .agent-badge {
        display: inline-block;
        padding: 0.4rem 1rem;
        margin: 0.3rem;
        border-radius: 20px;
        background: linear-gradient(135deg, #e8f4f8, #d1e7f7);
        color: #1f77b4;
        font-weight: 600;
        font-size: 0.9rem;
        box-shadow: 0 2px 4px rgba(0, 0, 0, 0.1);
    }
    .tab-container {
        background: white;
        border-radius: 10px;
        padding: 1.5rem;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.05);
        margin-top: 1rem;
    }
</style>
""", unsafe_allow_html=True)

@st.cache_data(ttl=settings.METRICS_CACHE_TTL)
def fetch_metrics():
    """Fetch system metrics from API."""
    try:
        response = requests.get(f"{API_URL}/metrics", timeout=5)
        if response.status_code == 200:
            return response.json().get("json", {})
    except Exception as e:
        st.error(f"Failed to fetch metrics: {str(e)[:100]}")
    return {}



@st.cache_data(ttl=settings.EVAL_CACHE_TTL)
def run_evaluation():
    """Run golden test evaluation."""
    try:
        # Determine if running in Docker
        running_in_docker = os.getenv("RUNNING_IN_DOCKER") == "true"

        # Prepare environment for subprocess
        env = os.environ.copy()

        if running_in_docker:
            # Inside Docker, use the internal API service
            env["API_URL"] = "http://api:8000"
        else:
            # Outside Docker, use localhost
            env["API_URL"] = settings.API_URL

        result = subprocess.run(
            [sys.executable, str(settings.PROJECT_ROOT / "evals" / "run_golden_set.py"), "--mode", "api"],
            capture_output=True,
            text=True,
            cwd=settings.PROJECT_ROOT,
            env=env
        )

        return {
            "success": result.returncode == 0,
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def create_agent_performance_chart(metrics_data):
    if not metrics_data.get("agent_performance"):
        return None

    df = pd.DataFrame(metrics_data["agent_performance"]).T.reset_index()
    df.columns = ["Agent", "Invocations", "Success Rate", "Avg Duration", "P95 Duration"]

    fig = go.Figure()
    fig.add_trace(go.Bar(
        name="Success Rate",
        x=df["Agent"],
        y=df["Success Rate"],
        marker_color="#2ca02c",
        yaxis="y"
    ))
    fig.add_trace(go.Scatter(
        name="Avg Duration (ms)",
        x=df["Agent"],
        y=df["Avg Duration"],
        mode="lines+markers",
        yaxis="y2",
        line=dict(color="#ff7f0e", width=3),
        marker=dict(size=10)
    ))

    fig.update_layout(
        title="Agent Performance",
        yaxis=dict(title="Success Rate", tickformat=".0%", range=[0, 1]),
        yaxis2=dict(title="Avg Duration (ms)", overlaying="y", side="right"),
        hovermode="x unified",
        height=400
    )
    return fig


def create_resolution_chart(metrics_data):
    resolutions = metrics_data.get("resolutions", {})
    if not resolutions:
        return None

    labels = []
    values = []
    colors = []

    color_map = {
        "resolved": "#2ca02c",
        "mitigated": "#ff7f0e",
        "escalated": "#d62728",
        "failed": "#7f7f7f",
        "pending": "#9467bd"
    }

    for status, count in resolutions.items():
        if count > 0:
            labels.append(status.capitalize())
            values.append(count)
            colors.append(color_map.get(status, "#1f77b4"))

    fig = go.Figure(data=[go.Pie(
        labels=labels,
        values=values,
        hole=0.4,
        marker=dict(colors=colors)
    )])
    fig.update_layout(title="Resolution Distribution", height=400)
    return fig


def create_sequence_sunburst(metrics_data):
    sequences = metrics_data.get("agent_sequences", {})
    if not sequences:
        return None

    top_sequences = sorted(sequences.items(), key=lambda x: x[1], reverse=True)[:10]
    labels, parents, values = [], [], []

    for seq, count in top_sequences:
        agents = seq.split(" → ")
        for i, agent in enumerate(agents):
            labels.append(agent)
            parents.append(" → ".join(agents[:i]) if i > 0 else "")
            values.append(count)

    fig = go.Figure(go.Sunburst(
        labels=labels,
        parents=parents,
        values=values,
        branchvalues="total"
    ))
    fig.update_layout(title="Common Agent Sequences", height=400)
    return fig

with st.sidebar:
    st.markdown("###  System Metrics")

    if st.button(" Refresh Metrics", use_container_width=True):
        st.cache_data.clear()
        st.rerun()

    metrics_data = fetch_metrics()

    if metrics_data:
        col1, col2 = st.columns(2)
        col1.metric("Conversations", metrics_data.get("conversations_total", 0))
        col2.metric("Error Rate", f"{metrics_data.get('error_rate', 0):.1%}")

        st.markdown("---")
        try:
            health = requests.get(f"{API_URL}/health", timeout=2).json()
            if health.get("status") == "healthy":
                st.success(" API Healthy")
                st.caption(f"Uptime: {int(health.get('uptime_seconds', 0) // 3600)}h")
            else:
                st.error(" API Unhealthy")
        except:
            st.error(" API Offline")

    st.markdown("---")
    st.page_link("https://github.com", label="GitHub Repository", icon="📁")
    st.page_link(f"{API_URL}/docs", label="API Documentation", icon="📚")

st.markdown('<div class="main-header">🤖 Multi-Agent Support System</div>', unsafe_allow_html=True)
st.markdown(
    '<div class="sub-header">Intelligent Customer Support Powered by Gemini & LangGraph</div>',
    unsafe_allow_html=True
)

tab1, tab2, tab3 = st.tabs(["💬 Live Chat", "📊 Analytics Dashboard", "🧪 Evaluation"])

with tab1:
    st.markdown("### 💬 Test the Multi-Agent System")

    if "messages" not in st.session_state:
        st.session_state.messages = []
        st.session_state.agent_paths = []

    for i, msg in enumerate(st.session_state.messages):
        with st.chat_message(msg["role"]):
            st.write(msg["content"])

    if prompt := st.chat_input("Describe your customer support issue..."):
        st.session_state.messages.append({"role": "user", "content": prompt})

        with st.chat_message("assistant"):
            try:
                response = requests.post(
                    f"{API_URL}/support/chat",
                    json={"message": prompt, "customer_id": "demo_user"},
                    headers={"X-API-Key": API_KEY},
                    timeout=45
                )

                data = response.json()
                st.info(data.get("reply", "No response"))
                st.session_state.messages.append(
                    {"role": "assistant", "content": data.get("reply", "")}
                )
            except Exception as e:
                st.error(f"Request failed: {str(e)[:100]}")

with tab2:
    st.markdown("### 📊 System Analytics")

    metrics_data = fetch_metrics()
    if not metrics_data:
        st.warning("No metrics available.")
        st.stop()

    col1, col2 = st.columns(2)
    with col1:
        chart = create_agent_performance_chart(metrics_data)
        if chart:
            st.plotly_chart(chart, use_container_width=True)
    with col2:
        chart = create_resolution_chart(metrics_data)
        if chart:
            st.plotly_chart(chart, use_container_width=True)

with tab3:
    st.markdown("### 🧪 Golden Set Evaluation")

    if st.button("▶️ Run Evaluation", type="primary"):
        result = run_evaluation()
        if result.get("success"):
            st.success("Evaluation passed")
        else:
            st.error(" Evaluation failed")

        st.code(result.get("stdout", ""))
