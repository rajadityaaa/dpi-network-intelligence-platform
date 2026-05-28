"""
llm_analyst.py — Step 7 (Groq version)
========================================
Loads flows_with_anomalies.csv, summarises it into compact context,
and sends user questions to Llama 3.1 70B via the Groq API (free tier).

Get your free API key at: https://console.groq.com

Used standalone OR imported by dashboard/app.py for the chat tab.
"""

import os
import json
import pandas as pd
import numpy as np
from groq import Groq


# ─────────────────────────────────────────────────────────────
# Model config
# ─────────────────────────────────────────────────────────────
GROQ_MODEL   = "llama-3.3-70b-versatile"   # best free model on Groq
MAX_TOKENS   = 1024
SYSTEM_PROMPT = """You are a senior network security analyst reviewing
real-time DPI (Deep Packet Inspection) telemetry.

You are given a compact summary of network flows captured and analysed
by a C++17 multi-threaded DPI engine combined with an ML anomaly detector
(Isolation Forest). The flows include metadata such as app type, SNI,
packet counts, byte counts, duration, and anomaly scores.

Answer questions concisely and analytically. When flagging suspicious
behaviour, explain WHY it is suspicious based on the data. Format
numbers clearly. Use bullet points for lists. Be direct."""


# ─────────────────────────────────────────────────────────────
# 1. Build compact context from CSV
# ─────────────────────────────────────────────────────────────
def build_context(csv_path: str, max_rows: int = 1000) -> str:
    if not os.path.exists(csv_path):
        return "No flow data available. Run the DPI engine and anomaly detector first."

    df = pd.read_csv(csv_path)
    total = len(df)

    # ── Anomaly stats ──
    anomalies = int((df["anomaly_label"] == "ANOMALY").sum()) \
                if "anomaly_label" in df.columns else 0

    # ── Blocked stats ──
    blocked_count = 0
    blocked_ips   = []
    blocked_apps  = []
    if "is_blocked" in df.columns:
        blocked_df    = df[df["is_blocked"] == 1]
        blocked_count = len(blocked_df)
        blocked_ips   = blocked_df["src_ip"].value_counts().head(5).index.tolist()
        blocked_apps  = blocked_df["app_type"].value_counts().head(5).index.tolist()

    # ── Top apps ──
    top_apps = df["app_type"].value_counts().head(8).to_dict() \
               if "app_type" in df.columns else {}

    # ── Top anomalous flows ──
    top_anom_rows = []
    if "anomaly_score" in df.columns and "anomaly_label" in df.columns:
        top_anom = df[df["anomaly_label"] == "ANOMALY"].nlargest(5, "anomaly_score")
        for _, r in top_anom.iterrows():
            top_anom_rows.append({
                "score"    : round(float(r["anomaly_score"]), 4),
                "app"      : str(r.get("app_type", "?")),
                "sni"      : str(r.get("sni", "")),
                "src_ip"   : str(r.get("src_ip", "?")),
                "dst_ip"   : str(r.get("dst_ip", "?")),
                "packets"  : int(r.get("total_packets", 0)),
                "bytes"    : int(r.get("total_bytes", 0)),
                "duration" : int(r.get("duration_ms", 0)),
                "blocked"  : bool(r.get("is_blocked", False)),
            })

    # ── Protocol breakdown ──
    proto_counts = df["protocol"].value_counts().to_dict() \
                   if "protocol" in df.columns else {}

    # ── Byte stats ──
    byte_stats = {}
    if "total_bytes" in df.columns:
        byte_stats = {
            "total_bytes" : int(df["total_bytes"].sum()),
            "avg_bytes"   : round(float(df["total_bytes"].mean()), 1),
            "max_bytes"   : int(df["total_bytes"].max()),
        }

    # ── Duration stats ──
    duration_stats = {}
    if "duration_ms" in df.columns:
        non_zero = df[df["duration_ms"] > 0]["duration_ms"]
        if len(non_zero):
            duration_stats = {
                "avg_duration_ms" : round(float(non_zero.mean()), 1),
                "max_duration_ms" : int(non_zero.max()),
            }

    # ── Per-app bytes ──
    app_bytes = {}
    if "app_type" in df.columns and "total_bytes" in df.columns:
        app_bytes = df.groupby("app_type")["total_bytes"].sum() \
                      .sort_values(ascending=False).head(8).to_dict()
        app_bytes = {k: int(v) for k, v in app_bytes.items()}

    context = f"""
=== NETWORK FLOW SUMMARY (last {total} flows) ===

OVERVIEW
  Total flows analysed : {total}
  Anomalous flows      : {anomalies}  ({anomalies/total*100:.1f}%)
  Blocked flows        : {blocked_count}   ({blocked_count/total*100:.1f}%)

BLOCKING SUMMARY
  Total blocked flows  : {blocked_count}
  {"No flows were blocked — engine was run without --block-app or --block-ip flags." if blocked_count == 0 else ""}
  Blocked app types    : {json.dumps(blocked_apps)}
  Source IPs that had blocked traffic (because they used blocked apps): {json.dumps(blocked_ips)}
  Note: IPs listed above were NOT explicitly blocked by --block-ip. They were blocked because they used a blocked app.

PROTOCOL BREAKDOWN
{json.dumps(proto_counts, indent=2)}

TOP APPS BY FLOW COUNT
{json.dumps(top_apps, indent=2)}

TOP APPS BY BYTES TRANSFERRED
{json.dumps(app_bytes, indent=2)}

BYTE STATS
{json.dumps(byte_stats, indent=2)}

FLOW DURATION STATS
{json.dumps(duration_stats, indent=2)}

TOP 5 MOST ANOMALOUS FLOWS
{json.dumps(top_anom_rows, indent=2)}
""".strip()

    return context

def ask_groq(
    question: str,
    context: str,
    history: list = None,
    stream: bool = True,
) -> str:
    """
    Send question + context to Groq (Llama 3.1 70B) and return response.

    Args:
        question : User's natural language question
        context  : Compact flow summary (from build_context)
        history  : Optional list of prior {role, content} dicts
        stream   : Stream tokens to stdout if True

    Returns:
        Full response string
    """
    client = Groq()   # reads GROQ_API_KEY from environment

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Add conversation history (last 6 exchanges)
    if history:
        messages.extend(history[-12:])

    # Current question with context injected
    user_content = f"""Here is the current network flow summary:

{context}

---

Question: {question}"""

    messages.append({"role": "user", "content": user_content})

    full_response = ""

    if stream:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=0.3,
            stream=True,
        )
        for chunk in completion:
            text = chunk.choices[0].delta.content or ""
            print(text, end="", flush=True)
            full_response += text
        print()
    else:
        completion = client.chat.completions.create(
            model=GROQ_MODEL,
            messages=messages,
            max_tokens=MAX_TOKENS,
            temperature=0.3,
            stream=False,
        )
        full_response = completion.choices[0].message.content

    return full_response


# ─────────────────────────────────────────────────────────────
# 3. Standalone CLI loop
# ─────────────────────────────────────────────────────────────
def run_cli(csv_path: str):
    print("\n" + "="*60)
    print("  DPI Network Analyst — Powered by Groq + Llama 3.1 70B")
    print("  Type 'quit' to exit | 'refresh' to reload data")
    print("="*60 + "\n")

    if not os.environ.get("GROQ_API_KEY"):
        print("[ERROR] GROQ_API_KEY not set.")
        print("  Get your free key at: https://console.groq.com")
        print("  Then run:  set GROQ_API_KEY=gsk_...")
        return

    context = build_context(csv_path)
    history = []

    sample_questions = [
        "What was the most suspicious traffic?",
        "Which IPs were blocked and why?",
        "Is there any sign of a port scan or DDoS?",
        "Which app generated the most bandwidth?",
        "Summarise all anomalies found.",
    ]

    print("Sample questions:")
    for i, q in enumerate(sample_questions, 1):
        print(f"  {i}. {q}")
    print()

    while True:
        try:
            user_input = input("You: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nExiting.")
            break

        if not user_input:
            continue
        if user_input.lower() == "quit":
            break
        if user_input.lower() == "refresh":
            context = build_context(csv_path)
            print("[Data refreshed]\n")
            continue

        print("\nAnalyst: ", end="")
        response = ask_groq(user_input, context, history, stream=True)

        history.append({"role": "user",      "content": user_input})
        history.append({"role": "assistant",  "content": response})
        history = history[-12:]
        print()


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    csv_path     = os.path.join(project_root, "flows_with_anomalies.csv")
    run_cli(csv_path)