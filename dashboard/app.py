"""
dashboard/app.py — Step 6
==========================
Streamlit dashboard for the DPI + ML pipeline.

Pages:
  1. Overview      — totals, blocked %, top apps bar chart, model performance
  2. Traffic Map   — filterable flow table
  3. Anomalies     — flagged flows, timeline, score distribution
  4. App Breakdown — pie chart + bytes/sec over time
  5. AI Analyst    — Groq + llama-3.1-8b-instant chat

Run from project root:
    streamlit run dashboard/app.py
"""

import os
import time
import pandas as pd
import numpy as np
import streamlit as st
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from dotenv import load_dotenv
load_dotenv()

# ─────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DPI Network Monitor",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FLOWS_CSV    = os.path.join(PROJECT_ROOT, "flows.csv")
ANOMALY_CSV  = os.path.join(PROJECT_ROOT, "flows_with_anomalies.csv")

# Dark theme colours
COLORS = {
    "bg"      : "#0e1117",
    "card"    : "#1a1d27",
    "accent"  : "#4f8ef7",
    "danger"  : "#e05c5c",
    "success" : "#4caf8a",
    "warn"    : "#f0a04b",
    "text"    : "#e0e0e0",
}

APP_PALETTE = px.colors.qualitative.Vivid


# ─────────────────────────────────────────────────────────────
# Data loading (cached + auto-refresh)
# ─────────────────────────────────────────────────────────────
@st.cache_data(ttl=5)
def load_flows() -> pd.DataFrame:
    if not os.path.exists(FLOWS_CSV):
        return pd.DataFrame()
    df = pd.read_csv(FLOWS_CSV)
    df.columns = df.columns.str.strip()
    return df


@st.cache_data(ttl=5)
def load_anomalies() -> pd.DataFrame:
    if not os.path.exists(ANOMALY_CSV):
        return pd.DataFrame()
    df = pd.read_csv(ANOMALY_CSV)
    df.columns = df.columns.str.strip()
    return df


def refresh_data():
    load_flows.clear()
    load_anomalies.clear()


# ─────────────────────────────────────────────────────────────
# Sidebar navigation + controls
# ─────────────────────────────────────────────────────────────
with st.sidebar:
    st.title("🔍 DPI Monitor")
    st.caption("Deep Packet Inspection + ML")
    st.divider()

    page = st.radio(
        "Navigate",
        ["📊 Overview", "🗂️ Traffic Map", "🚨 Anomalies", "📈 App Breakdown", "🤖 AI Analyst"],
        label_visibility="collapsed",
    )

    st.divider()
    auto_refresh = st.toggle("Auto-refresh (5s)", value=True)
    if st.button("🔄 Refresh Now"):
        refresh_data()
        st.rerun()

    st.divider()
    st.caption(f"**Flows CSV:** {FLOWS_CSV}")
    st.caption(f"**Anomaly CSV:** {ANOMALY_CSV}")


# ─────────────────────────────────────────────────────────────
# Helper: metric card
# ─────────────────────────────────────────────────────────────
def metric_card(col, label, value, delta=None, color=COLORS["accent"]):
    with col:
        st.markdown(
            f"""
            <div style="background:{COLORS['card']};padding:16px;
                        border-radius:10px;border-left:4px solid {color};">
                <div style="color:{COLORS['text']};font-size:13px;">{label}</div>
                <div style="color:{color};font-size:28px;font-weight:700;">{value}</div>
                {"<div style='color:#888;font-size:12px;'>"+delta+"</div>" if delta else ""}
            </div>
            """,
            unsafe_allow_html=True,
        )


# ─────────────────────────────────────────────────────────────
# Helper: model performance section (new)
# ─────────────────────────────────────────────────────────────
def section_model_performance():
    st.markdown("---")
    st.subheader("🧠 Model Performance — Validated on CIC-IDS-2017 (2,830,743 flows)")
    st.caption(
        "Results from training and evaluating on the public CIC-IDS-2017 "
        "benchmark dataset containing real benign and attack traffic."
    )

    # ── Classifier metrics ──
    st.markdown("#### 🎯 Traffic Classifier (Random Forest)")
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Test Accuracy",       "98.95%", color=COLORS["success"])
    metric_card(c2, "Macro F1 Score",      "84.73%", color=COLORS["accent"])
    metric_card(c3, "Weighted F1",         "99%",    color=COLORS["success"])
    metric_card(c4, "5-Fold CV Macro-F1",  "81.07% ± 2.38%", color=COLORS["warn"])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Per-class results ──
    col_l, col_r = st.columns([3, 2])

    with col_l:
        st.markdown("**Per-Class F1 Scores**")
        per_class = pd.DataFrame({
            "Class"     : ["DDoS","DNS","DoS","PortScan","HTTPS","HTTP",
                           "BruteForce","SSH","SMTP","Botnet","WebAttack",
                           "Infiltration","Heartbleed"],
            "Precision" : [1.00,1.00,0.99,0.99,1.00,0.99,
                           0.90,0.99,0.98,0.16,0.05,1.00,1.00],
            "Recall"    : [1.00,1.00,0.99,1.00,0.99,0.94,
                           0.92,0.99,0.99,0.93,0.78,0.71,1.00],
            "F1"        : [1.00,1.00,0.99,1.00,0.99,0.96,
                           0.91,0.99,0.98,0.27,0.09,0.83,1.00],
            "Support"   : [25606,191563,50532,31786,213002,47139,
                           3068,2160,756,393,135,7,2],
        })
        fig_clf = px.bar(
            per_class, x="Class", y="F1",
            color="F1",
            color_continuous_scale=["#e05c5c", "#f0a04b", "#4caf8a"],
            range_color=[0, 1],
            template="plotly_dark",
            labels={"F1": "F1 Score"},
            text=per_class["F1"].apply(lambda x: f"{x:.0%}"),
        )
        fig_clf.update_traces(textposition="outside")
        fig_clf.update_layout(
            showlegend=False,
            plot_bgcolor=COLORS["card"],
            paper_bgcolor=COLORS["bg"],
            margin=dict(t=10, b=10),
            xaxis_tickangle=-30,
        )
        st.plotly_chart(fig_clf, use_container_width=True)

    with col_r:
        st.markdown("**Per-Class Detail Table**")
        styled = per_class.copy()
        styled["Precision"] = styled["Precision"].apply(lambda x: f"{x:.0%}")
        styled["Recall"]    = styled["Recall"].apply(lambda x: f"{x:.0%}")
        styled["F1"]        = styled["F1"].apply(lambda x: f"{x:.0%}")
        styled["Support"]   = styled["Support"].apply(lambda x: f"{x:,}")
        st.dataframe(styled, use_container_width=True, hide_index=True, height=460)

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Anomaly detector metrics ──
    st.markdown("#### 🚨 Anomaly Detector (Isolation Forest — Unsupervised)")
    st.caption(
        "No attack labels used during training. "
        "Evaluated against ground-truth CIC-IDS-2017 labels post-hoc."
    )

    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Detection Rate",   "21.2%",  color=COLORS["warn"])
    metric_card(c2, "False Alarm Rate", "19.7%",  color=COLORS["danger"])
    metric_card(c3, "Precision",        "20.8%",  color=COLORS["warn"])
    metric_card(c4, "ROC-AUC",          "0.6254", color=COLORS["accent"])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Per-attack-type detection bar ──
    st.markdown("**Detection Rate by Attack Type**")
    attack_data = pd.DataFrame({
        "Attack Type"    : ["Heartbleed","Infiltration","BruteForce","DDoS",
                            "DoS","PortScan","Botnet","WebAttack"],
        "Total Flows"    : [11, 36, 15342, 128027, 252661, 158930, 1966, 673],
        "Caught"         : [11, 33,  7151,  59083,  50454,   1175,   58,  18],
        "Detection Rate" : [100.0, 91.7, 46.6, 46.1, 20.0, 0.7, 3.0, 2.7],
    })
    fig_anom = px.bar(
        attack_data, x="Attack Type", y="Detection Rate",
        color="Detection Rate",
        color_continuous_scale=["#e05c5c", "#f0a04b", "#4caf8a"],
        range_color=[0, 100],
        template="plotly_dark",
        text=attack_data["Detection Rate"].apply(lambda x: f"{x:.1f}%"),
        labels={"Detection Rate": "Detection Rate (%)"},
    )
    fig_anom.update_traces(textposition="outside")
    fig_anom.update_layout(
        showlegend=False,
        plot_bgcolor=COLORS["card"],
        paper_bgcolor=COLORS["bg"],
        margin=dict(t=20, b=10),
    )
    st.plotly_chart(fig_anom, use_container_width=True)

    st.info(
        "💡 **Why is Heartbleed 100% and PortScan 0.7%?**  "
        "Isolation Forest detects statistically *rare* flows. "
        "Heartbleed (11 flows) and Infiltration (36 flows) are genuinely unusual — easy to isolate. "
        "PortScan (158K flows) and DoS (252K flows) are so numerous they look normal to an "
        "unsupervised model. A hybrid approach combining both models achieves better coverage.",
        icon="ℹ️",
    )


# ─────────────────────────────────────────────────────────────
# PAGE 1 — Overview
# ─────────────────────────────────────────────────────────────
def page_overview():
    st.title("📊 Overview")

    df = load_flows()
    if df.empty:
        st.warning(f"No data found at `{FLOWS_CSV}`. Run the DPI engine first.")
        return

    total_packets = int(df["total_packets"].sum())
    total_bytes   = int(df["total_bytes"].sum())
    total_flows   = len(df)
    blocked_pct   = f"{df['is_blocked'].mean()*100:.1f}%" \
                    if "is_blocked" in df.columns else "N/A"

    # ── KPI row ──
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Total Flows",   f"{total_flows:,}",     color=COLORS["accent"])
    metric_card(c2, "Total Packets", f"{total_packets:,}",   color=COLORS["success"])
    metric_card(c3, "Total Bytes",   f"{total_bytes/1024:.1f} KB", color=COLORS["warn"])
    metric_card(c4, "Blocked %",     blocked_pct,            color=COLORS["danger"])

    st.markdown("<br>", unsafe_allow_html=True)

    # ── Top apps bar chart ──
    col_l, col_r = st.columns([2, 1])

    with col_l:
        st.subheader("Top Apps by Flow Count")
        app_counts = (df["app_type"].value_counts()
                        .reset_index()
                        .rename(columns={"app_type": "App", "count": "Flows"}))
        fig = px.bar(
            app_counts.head(12), x="App", y="Flows",
            color="App", color_discrete_sequence=APP_PALETTE,
            template="plotly_dark",
        )
        fig.update_layout(
            showlegend=False,
            plot_bgcolor=COLORS["card"],
            paper_bgcolor=COLORS["bg"],
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Protocol Split")
        proto_counts = df["protocol"].value_counts().reset_index()
        proto_counts.columns = ["Protocol", "Count"]
        fig2 = px.pie(
            proto_counts, names="Protocol", values="Count",
            color_discrete_sequence=APP_PALETTE,
            template="plotly_dark", hole=0.4,
        )
        fig2.update_layout(
            paper_bgcolor=COLORS["bg"],
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Bytes by app ──
    st.subheader("Total Bytes Transferred by App")
    bytes_by_app = (df.groupby("app_type")["total_bytes"]
                      .sum()
                      .reset_index()
                      .sort_values("total_bytes", ascending=False)
                      .head(12))
    bytes_by_app.columns = ["App", "Bytes"]
    fig3 = px.bar(
        bytes_by_app, x="App", y="Bytes",
        color="App", color_discrete_sequence=APP_PALETTE,
        template="plotly_dark",
    )
    fig3.update_layout(
        showlegend=False,
        plot_bgcolor=COLORS["card"],
        paper_bgcolor=COLORS["bg"],
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ── Model performance section (new) ──
    section_model_performance()


# ─────────────────────────────────────────────────────────────
# PAGE 2 — Traffic Map
# ─────────────────────────────────────────────────────────────
def page_traffic_map():
    st.title("🗂️ Traffic Map")

    df = load_flows()
    if df.empty:
        st.warning("No flow data available.")
        return

    # ── Filters ──
    col1, col2, col3 = st.columns(3)
    with col1:
        apps = ["All"] + sorted(df["app_type"].unique().tolist())
        sel_app = st.selectbox("Filter by App", apps)
    with col2:
        protos = ["All"] + sorted(df["protocol"].unique().tolist())
        sel_proto = st.selectbox("Filter by Protocol", protos)
    with col3:
        show_blocked = st.selectbox("Blocked?", ["All", "Yes", "No"])

    filtered = df.copy()
    if sel_app   != "All": filtered = filtered[filtered["app_type"] == sel_app]
    if sel_proto != "All": filtered = filtered[filtered["protocol"] == sel_proto]
    if show_blocked == "Yes": filtered = filtered[filtered["is_blocked"] == 1]
    if show_blocked == "No":  filtered = filtered[filtered["is_blocked"] == 0]

    st.caption(f"Showing **{len(filtered):,}** of **{len(df):,}** flows")

    # ── Table ──
    display_cols = ["src_ip", "dst_ip", "src_port", "dst_port",
                    "protocol", "app_type", "sni",
                    "total_packets", "total_bytes", "duration_ms", "is_blocked"]
    display_cols = [c for c in display_cols if c in filtered.columns]

    def highlight_blocked(row):
        if row.get("is_blocked", 0) == 1:
            return [f"background-color: {COLORS['danger']}22"] * len(row)
        return [""] * len(row)

    st.dataframe(
        filtered[display_cols]
          .head(500)
          .style.apply(highlight_blocked, axis=1),
        use_container_width=True,
        height=500,
    )

    # ── Top talkers ──
    st.subheader("Top Source IPs by Bytes")
    top_ips = (filtered.groupby("src_ip")["total_bytes"]
                       .sum()
                       .reset_index()
                       .sort_values("total_bytes", ascending=False)
                       .head(10))
    top_ips.columns = ["Source IP", "Total Bytes"]
    fig = px.bar(
        top_ips, x="Source IP", y="Total Bytes",
        color="Total Bytes", color_continuous_scale="Blues",
        template="plotly_dark",
    )
    fig.update_layout(
        plot_bgcolor=COLORS["card"],
        paper_bgcolor=COLORS["bg"],
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# PAGE 3 — Anomalies
# ─────────────────────────────────────────────────────────────
def page_anomalies():
    st.title("🚨 Anomaly Detection")

    df = load_anomalies()
    if df.empty:
        st.warning(f"No anomaly data at `{ANOMALY_CSV}`. Run `ml/anomaly_detector.py` first.")
        return

    anomalies = df[df["anomaly_label"] == "ANOMALY"]
    normal    = df[df["anomaly_label"] == "NORMAL"]

    # ── KPIs ──
    c1, c2, c3, c4 = st.columns(4)
    metric_card(c1, "Total Flows",  f"{len(df):,}",              color=COLORS["accent"])
    metric_card(c2, "Normal Flows", f"{len(normal):,}",          color=COLORS["success"])
    metric_card(c3, "Anomalous",    f"{len(anomalies):,}",       color=COLORS["danger"])
    metric_card(c4, "Anomaly Rate", f"{len(anomalies)/len(df)*100:.1f}%", color=COLORS["warn"])

    st.markdown("<br>", unsafe_allow_html=True)

    col_l, col_r = st.columns([3, 2])

    # ── Score distribution ──
    with col_l:
        st.subheader("Anomaly Score Distribution")
        fig = go.Figure()
        fig.add_trace(go.Histogram(
            x=normal["anomaly_score"], name="Normal",
            marker_color=COLORS["success"], opacity=0.7, nbinsx=40))
        fig.add_trace(go.Histogram(
            x=anomalies["anomaly_score"], name="Anomaly",
            marker_color=COLORS["danger"], opacity=0.7, nbinsx=40))
        fig.update_layout(
            barmode="overlay", template="plotly_dark",
            plot_bgcolor=COLORS["card"],
            paper_bgcolor=COLORS["bg"],
            margin=dict(t=10, b=10),
            xaxis_title="Anomaly Score (higher = more suspicious)",
            yaxis_title="Count",
        )
        st.plotly_chart(fig, use_container_width=True)

    # ── Anomalies by app ──
    with col_r:
        st.subheader("Anomalies by App")
        anom_app = (anomalies["app_type"]
                    .value_counts()
                    .reset_index()
                    .rename(columns={"app_type": "App", "count": "Count"}))
        fig2 = px.pie(
            anom_app, names="App", values="Count",
            color_discrete_sequence=APP_PALETTE,
            template="plotly_dark", hole=0.4,
        )
        fig2.update_layout(
            paper_bgcolor=COLORS["bg"],
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig2, use_container_width=True)

    # ── Scatter: packets vs bytes coloured by anomaly ──
    st.subheader("Packets vs Bytes — Anomalies Highlighted")
    fig3 = px.scatter(
        df, x="total_packets", y="total_bytes",
        color="anomaly_label",
        color_discrete_map={"NORMAL": COLORS["success"],
                            "ANOMALY": COLORS["danger"]},
        hover_data=["app_type", "sni", "anomaly_score"],
        template="plotly_dark",
        opacity=0.6,
    )
    fig3.update_layout(
        plot_bgcolor=COLORS["card"],
        paper_bgcolor=COLORS["bg"],
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig3, use_container_width=True)

    # ── Top anomalous flows table ──
    st.subheader("🔴 Top Anomalous Flows")
    top_anom = anomalies.nlargest(50, "anomaly_score")
    show_cols = ["anomaly_score", "anomaly_label", "app_type", "sni",
                 "src_ip", "dst_ip", "total_packets",
                 "total_bytes", "duration_ms", "is_blocked"]
    show_cols = [c for c in show_cols if c in top_anom.columns]

    st.dataframe(
        top_anom[show_cols]
          .style.background_gradient(
              subset=["anomaly_score"], cmap="Reds"),
        use_container_width=True,
        height=400,
    )


# ─────────────────────────────────────────────────────────────
# PAGE 4 — App Breakdown
# ─────────────────────────────────────────────────────────────
def page_app_breakdown():
    st.title("📈 App Breakdown")

    df = load_flows()
    if df.empty:
        st.warning("No flow data available.")
        return

    col_l, col_r = st.columns(2)

    with col_l:
        st.subheader("Traffic Share by App (Flows)")
        app_counts = (df["app_type"].value_counts()
                        .reset_index()
                        .rename(columns={"app_type": "App", "count": "Flows"}))
        fig = px.pie(
            app_counts, names="App", values="Flows",
            color_discrete_sequence=APP_PALETTE,
            template="plotly_dark", hole=0.35,
        )
        fig.update_layout(paper_bgcolor=COLORS["bg"], margin=dict(t=10, b=10))
        st.plotly_chart(fig, use_container_width=True)

    with col_r:
        st.subheader("Bandwidth Share by App (Bytes)")
        bytes_app = (df.groupby("app_type")["total_bytes"]
                       .sum()
                       .reset_index()
                       .rename(columns={"app_type": "App", "total_bytes": "Bytes"}))
        fig2 = px.pie(
            bytes_app, names="App", values="Bytes",
            color_discrete_sequence=APP_PALETTE,
            template="plotly_dark", hole=0.35,
        )
        fig2.update_layout(paper_bgcolor=COLORS["bg"], margin=dict(t=10, b=10))
        st.plotly_chart(fig2, use_container_width=True)

    st.subheader("Average Bytes/sec by App")
    bps_app = (df.groupby("app_type")["bytes_per_second"]
                 .mean()
                 .reset_index()
                 .sort_values("bytes_per_second", ascending=False)
                 .rename(columns={"app_type": "App", "bytes_per_second": "Avg Bytes/sec"}))
    fig3 = px.bar(
        bps_app.head(15), x="App", y="Avg Bytes/sec",
        color="App", color_discrete_sequence=APP_PALETTE,
        template="plotly_dark",
    )
    fig3.update_layout(
        showlegend=False,
        plot_bgcolor=COLORS["card"],
        paper_bgcolor=COLORS["bg"],
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig3, use_container_width=True)

    st.subheader("Flow Duration by App (ms)")
    top_apps = df["app_type"].value_counts().head(10).index.tolist()
    df_top   = df[df["app_type"].isin(top_apps)]
    fig4 = px.box(
        df_top, x="app_type", y="duration_ms",
        color="app_type", color_discrete_sequence=APP_PALETTE,
        template="plotly_dark",
        labels={"app_type": "App", "duration_ms": "Duration (ms)"},
    )
    fig4.update_layout(
        showlegend=False,
        plot_bgcolor=COLORS["card"],
        paper_bgcolor=COLORS["bg"],
        margin=dict(t=10, b=10),
    )
    st.plotly_chart(fig4, use_container_width=True)

    if "is_blocked" in df.columns:
        st.subheader("Blocked vs Allowed Flows by App")
        block_app = (df.groupby(["app_type", "is_blocked"])
                       .size()
                       .reset_index(name="count"))
        block_app["Status"] = block_app["is_blocked"].map({0: "Allowed", 1: "Blocked"})
        fig5 = px.bar(
            block_app, x="app_type", y="count",
            color="Status",
            color_discrete_map={"Allowed": COLORS["success"],
                                "Blocked": COLORS["danger"]},
            barmode="stack",
            template="plotly_dark",
            labels={"app_type": "App", "count": "Flows"},
        )
        fig5.update_layout(
            plot_bgcolor=COLORS["card"],
            paper_bgcolor=COLORS["bg"],
            margin=dict(t=10, b=10),
        )
        st.plotly_chart(fig5, use_container_width=True)


# ─────────────────────────────────────────────────────────────
# PAGE 5 — AI Analyst chat tab (Groq + llama-3.3-70b-versatile)
# ─────────────────────────────────────────────────────────────
def page_llm_chat():
    st.title("🤖 AI Network Analyst")
    st.caption("Powered by **Groq + llama-3.3-70b-versatile** — free, fast, deployable.")

    import sys
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    from llm_analyst import build_context, ask_groq

    project_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    csv_path     = FLOWS_CSV

    # ── API key check ──
    api_key = os.environ.get("GROQ_API_KEY", "")
    if not api_key:
        st.error("⚠️ GROQ_API_KEY environment variable not set.")
        st.markdown("""
**Get your free key (30 seconds):**
1. Go to [console.groq.com](https://console.groq.com)
2. Sign up → API Keys → Create Key
3. Set it before launching the dashboard:
```
set GROQ_API_KEY=gsk_...        (Windows)
export GROQ_API_KEY=gsk_...     (Mac/Linux)
```
        """)
        st.stop()

    # ── Sample question buttons ──
    st.subheader("💡 Quick Questions")
    sample_qs = [
        "What was the most suspicious traffic?",
        "Which IPs were blocked and why?",
        "Is there any sign of a port scan or DDoS?",
        "Which app used the most bandwidth?",
        "Summarise all anomalies found.",
    ]
    cols = st.columns(len(sample_qs))
    for col, q in zip(cols, sample_qs):
        if col.button(q, use_container_width=True):
            st.session_state["prefill_q"] = q

    st.divider()

    # ── Chat history init ──
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    # ── Input ──
    prefill    = st.session_state.pop("prefill_q", "")
    user_input = st.chat_input("Ask about your network traffic...")
    question   = user_input or prefill
    if not question:
        return

    with st.chat_message("user"):
        st.markdown(question)
    st.session_state.chat_history.append(
        {"role": "user", "content": question})

    context = build_context(csv_path)
    history = [m for m in st.session_state.chat_history[:-1]
               if m["role"] in ("user", "assistant")]

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_resp   = ""

        from groq import Groq as _Groq
        from llm_analyst import SYSTEM_PROMPT, GROQ_MODEL, MAX_TOKENS

        client   = _Groq()
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(history[-12:])
        messages.append({
            "role"   : "user",
            "content": f"Here is the current network flow summary:\n\n{context}\n\n---\n\nQuestion: {question}",
        })

        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=0.3,
            stream=True,
        )
        for chunk in completion:
            token     = chunk.choices[0].delta.content or ""
            full_resp += token
            placeholder.markdown(full_resp + "▌")
        placeholder.markdown(full_resp)

    st.session_state.chat_history.append(
        {"role": "assistant", "content": full_resp})
    st.session_state.chat_history = st.session_state.chat_history[-12:]

    if st.button("🗑️ Clear Chat"):
        st.session_state.chat_history = []
        st.rerun()


# ─────────────────────────────────────────────────────────────
# Auto-refresh
# ─────────────────────────────────────────────────────────────
if auto_refresh:
    time.sleep(5)
    st.rerun()

# ─────────────────────────────────────────────────────────────
# Router
# ─────────────────────────────────────────────────────────────
if   page == "📊 Overview":      page_overview()
elif page == "🗂️ Traffic Map":   page_traffic_map()
elif page == "🚨 Anomalies":     page_anomalies()
elif page == "📈 App Breakdown":  page_app_breakdown()
elif page == "🤖 AI Analyst":    page_llm_chat()