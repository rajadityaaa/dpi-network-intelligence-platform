"""
anomaly_detector.py — Step 5
==============================
Trains an Isolation Forest on normal traffic flows and flags anomalies.

Usage:
    python ml/anomaly_detector.py
    python ml/anomaly_detector.py --data flows.csv --contamination 0.05
"""

import os
import sys
import argparse
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import joblib
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline


# ─────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────
def load_data(csv_path: str) -> pd.DataFrame:
    print(f"[1/6] Loading data from {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"      Rows loaded : {len(df):,}")
    return df


# ─────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING  (same style as train_classifier.py)
# ─────────────────────────────────────────────────────────────
FEATURE_COLS = [
    'protocol_enc',
    'dst_port', 'src_port',
    'duration_ms', 'total_packets', 'total_bytes',
    'avg_packet_size', 'packets_per_second', 'bytes_per_second',
    'log_total_bytes', 'log_total_packets', 'log_duration_ms',
    'log_bps', 'log_pps',
    'dst_port_cat', 'bytes_per_pkt',
]

def engineer_features(df: pd.DataFrame) -> pd.DataFrame:
    print("\n[2/6] Feature engineering ...")

    proto_map = {'TCP': 0, 'UDP': 1, 'ICMP': 2}
    df['protocol_enc'] = df['protocol'].map(proto_map).fillna(3).astype(int)

    df['log_total_bytes']   = np.log1p(df['total_bytes'])
    df['log_total_packets'] = np.log1p(df['total_packets'])
    df['log_duration_ms']   = np.log1p(df['duration_ms'])
    df['log_bps']           = np.log1p(df['bytes_per_second'])
    df['log_pps']           = np.log1p(df['packets_per_second'])
    df['dst_port_cat']      = df['dst_port'].apply(
        lambda p: 0 if p == 443 else 1 if p == 80 else 2 if p == 53 else 3)
    df['bytes_per_pkt']     = df['total_bytes'] / (df['total_packets'] + 1e-9)

    # Fill any NaN with 0
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)

    print(f"      Features used : {FEATURE_COLS}")
    return df


# ─────────────────────────────────────────────────────────────
# 3. TRAIN ISOLATION FOREST
# ─────────────────────────────────────────────────────────────
def train_model(df: pd.DataFrame, contamination: float):
    print(f"\n[3/6] Training Isolation Forest "
          f"(contamination={contamination}) ...")

    X = df[FEATURE_COLS].values

    # Pipeline: scale → Isolation Forest
    model = Pipeline([
        ('scaler', StandardScaler()),
        ('iforest', IsolationForest(
            n_estimators=200,
            contamination=contamination,
            max_samples='auto',
            random_state=42,
            n_jobs=-1
        ))
    ])
    model.fit(X)

    # Raw anomaly scores (-1 = anomaly, +1 = normal from sklearn)
    raw_preds  = model.predict(X)                 # -1 or +1
    scores     = model.named_steps['iforest'] \
                      .score_samples(
                          model.named_steps['scaler'].transform(X))
    # Flip: more negative score = more anomalous
    # Normalise to 0-1 range where 1.0 = most anomalous
    norm_scores = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)

    labels = np.where(raw_preds == -1, 'ANOMALY', 'NORMAL')

    print(f"      Total flows  : {len(df):,}")
    print(f"      Normal       : {(labels == 'NORMAL').sum():,}")
    print(f"      Anomalies    : {(labels == 'ANOMALY').sum():,}")

    return model, norm_scores, labels


# ─────────────────────────────────────────────────────────────
# 4. SAVE RESULTS
# ─────────────────────────────────────────────────────────────
def save_results(df: pd.DataFrame, norm_scores, labels,
                 output_csv: str, models_dir: str, model):
    print(f"\n[4/6] Saving results ...")

    # Add columns to dataframe
    df['anomaly_score'] = np.round(norm_scores, 4)
    df['anomaly_label'] = labels

    # Save enriched CSV
    df.to_csv(output_csv, index=False)
    print(f"      Enriched CSV → {output_csv}")

    # Save model
    os.makedirs(models_dir, exist_ok=True)
    model_path = os.path.join(models_dir, 'anomaly_detector.pkl')
    joblib.dump({'model': model, 'feature_cols': FEATURE_COLS}, model_path)
    print(f"      Model saved  → {model_path}")

    return model_path


# ─────────────────────────────────────────────────────────────
# 5. SUMMARY + TOP 5 ANOMALIES
# ─────────────────────────────────────────────────────────────
def print_summary(df: pd.DataFrame):
    print(f"\n[5/6] Summary ...")

    total     = len(df)
    anomalies = (df['anomaly_label'] == 'ANOMALY').sum()
    normal    = total - anomalies

    print(f"\n{'='*55}")
    print(f"  ANOMALY DETECTION SUMMARY")
    print(f"{'='*55}")
    print(f"  Total flows     : {total:,}")
    print(f"  Normal flows    : {normal:,}  ({normal/total*100:.1f}%)")
    print(f"  Anomalous flows : {anomalies:,}  ({anomalies/total*100:.1f}%)")
    print(f"{'='*55}")

    print(f"\n  Top 5 Most Anomalous Flows:")
    print(f"  {'Score':>6}  {'App':<15} {'SNI':<25} {'Pkts':>6} {'Bytes':>8}")
    print(f"  {'-'*65}")

    top5 = df[df['anomaly_label'] == 'ANOMALY'] \
             .nlargest(5, 'anomaly_score')

    for _, row in top5.iterrows():
        sni = str(row.get('sni', ''))[:24]
        app = str(row.get('app_type', ''))[:14]
        print(f"  {row['anomaly_score']:>6.4f}  {app:<15} {sni:<25} "
              f"{int(row['total_packets']):>6} {int(row['total_bytes']):>8}")

    # Anomalies by app type
    print(f"\n  Anomalies by App Type:")
    anom_df = df[df['anomaly_label'] == 'ANOMALY']
    by_app  = anom_df['app_type'].value_counts().head(8)
    for app, cnt in by_app.items():
        bar = '█' * cnt
        print(f"    {app:<20} {cnt:>4}  {bar}")


# ─────────────────────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────────────────────
def make_plots(df: pd.DataFrame, models_dir: str):
    print(f"\n[6/6] Generating plots ...")

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle('Anomaly Detection — Isolation Forest', fontsize=14)

    # ── Plot 1: Score distribution ──
    ax = axes[0]
    normal_scores  = df.loc[df['anomaly_label'] == 'NORMAL',  'anomaly_score']
    anomaly_scores = df.loc[df['anomaly_label'] == 'ANOMALY', 'anomaly_score']
    ax.hist(normal_scores,  bins=40, alpha=0.6, color='steelblue', label='Normal')
    ax.hist(anomaly_scores, bins=40, alpha=0.6, color='crimson',   label='Anomaly')
    ax.set_title('Anomaly Score Distribution')
    ax.set_xlabel('Anomaly Score (higher = more suspicious)')
    ax.set_ylabel('Count')
    ax.legend()

    # ── Plot 2: Bytes vs Packets coloured by label ──
    ax = axes[1]
    colors = df['anomaly_label'].map({'NORMAL': 'steelblue', 'ANOMALY': 'crimson'})
    ax.scatter(df['total_packets'], df['total_bytes'],
               c=colors, alpha=0.4, s=10)
    ax.set_title('Packets vs Bytes')
    ax.set_xlabel('Total Packets')
    ax.set_ylabel('Total Bytes')
    from matplotlib.patches import Patch
    ax.legend(handles=[
        Patch(color='steelblue', label='Normal'),
        Patch(color='crimson',   label='Anomaly')
    ])

    # ── Plot 3: Anomaly count by app type ──
    ax = axes[2]
    anom_by_app = df[df['anomaly_label'] == 'ANOMALY']['app_type'] \
                    .value_counts().head(10)
    anom_by_app.plot(kind='barh', ax=ax, color='crimson', alpha=0.8)
    ax.set_title('Anomalies by App Type')
    ax.set_xlabel('Count')

    plt.tight_layout()
    plot_path = os.path.join(models_dir, 'anomaly_plots.png')
    plt.savefig(plot_path, dpi=120)
    print(f"      Plots saved → {plot_path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data',          default='flows.csv')
    parser.add_argument('--output',        default='flows_with_anomalies.csv')
    parser.add_argument('--contamination', type=float, default=0.05,
                        help='Expected fraction of anomalies (default 0.05 = 5%%)')
    args = parser.parse_args()

    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    models_dir   = os.path.join(script_dir, 'models')

    csv_path    = os.path.join(project_root, args.data)
    output_csv  = os.path.join(project_root, args.output)

    # Run pipeline
    df          = load_data(csv_path)
    df          = engineer_features(df)
    model, scores, labels = train_model(df, args.contamination)
    save_results(df, scores, labels, output_csv, models_dir, model)
    print_summary(df)
    make_plots(df, models_dir)

    print(f"\n{'='*55}")
    print(f"  Step 5 complete!")
    print(f"  Enriched CSV : flows_with_anomalies.csv")
    print(f"  Model        : ml/models/anomaly_detector.pkl")
    print(f"  Plots        : ml/models/anomaly_plots.png")
    print(f"{'='*55}\n")