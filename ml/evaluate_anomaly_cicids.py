"""
ml/evaluate_anomaly_cicids.py
==============================
Evaluates your Isolation Forest anomaly detector on CIC-IDS-2017.
Uses cic_label column to compute true positive / false positive rates.

Usage:
    python ml/evaluate_anomaly_cicids.py --data flows_cicids.csv
"""

import os
import argparse
import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (confusion_matrix, classification_report,
                             roc_auc_score)

FEATURE_COLS = [
    'protocol_enc', 'dst_port', 'src_port',
    'duration_ms', 'total_packets', 'total_bytes',
    'avg_packet_size', 'packets_per_second', 'bytes_per_second',
    'log_total_bytes', 'log_total_packets', 'log_duration_ms',
    'log_bps', 'log_pps', 'dst_port_cat', 'bytes_per_pkt',
]

def engineer_features(df):
    proto_map = {'TCP': 0, 'UDP': 1, 'ICMP': 2}
    df['protocol_enc'] = df['protocol'].map(proto_map).fillna(3).astype(int)
    df['log_total_bytes']   = np.log1p(df['total_bytes'])
    df['log_total_packets'] = np.log1p(df['total_packets'])
    df['log_duration_ms']   = np.log1p(df['duration_ms'])
    df['log_bps']           = np.log1p(df['bytes_per_second'])
    df['log_pps']           = np.log1p(df['packets_per_second'])
    df['dst_port_cat'] = df['dst_port'].apply(
        lambda p: 0 if p == 443 else 1 if p == 80 else 2 if p == 53 else 3)
    df['bytes_per_pkt'] = df['total_bytes'] / (df['total_packets'] + 1e-9)
    df[FEATURE_COLS] = df[FEATURE_COLS].fillna(0)
    return df

def run(csv_path, contamination=0.05):
    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path, low_memory=False)
    df = engineer_features(df)

    # Ground truth: BENIGN=0, anything else=1 (attack)
    df['is_attack'] = (df['cic_label'].str.strip().str.upper() != 'BENIGN').astype(int)
    attack_rate = df['is_attack'].mean()
    print(f"Rows: {len(df):,}  |  Attack rate: {attack_rate*100:.1f}%")

    # Use attack_rate as contamination for fair evaluation
    contamination = min(max(round(attack_rate, 2), 0.01), 0.49)
    print(f"Using contamination = {contamination}")

    X = df[FEATURE_COLS].values

    model = Pipeline([
        ('scaler', StandardScaler()),
        ('iforest', IsolationForest(
            n_estimators=200, contamination=contamination,
            max_samples='auto', random_state=42, n_jobs=-1))
    ])
    model.fit(X)

    raw_preds = model.predict(X)           # -1=anomaly, +1=normal
    scores = model.named_steps['iforest'].score_samples(
        model.named_steps['scaler'].transform(X))

    # Convert: anomaly predicted = 1, normal = 0
    y_pred = (raw_preds == -1).astype(int)
    y_true = df['is_attack'].values

    cm = confusion_matrix(y_true, y_pred)
    tn, fp, fn, tp = cm.ravel()

    tpr = tp / (tp + fn) if (tp + fn) > 0 else 0   # recall / detection rate
    fpr = fp / (fp + tn) if (fp + tn) > 0 else 0   # false alarm rate
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0

    try:
        auc = roc_auc_score(y_true, -scores)  # flip: lower score = more anomalous
    except:
        auc = 0.0

    print(f"\n{'='*60}")
    print(f"  ANOMALY DETECTOR RESULTS ON CIC-IDS-2017")
    print(f"{'='*60}")
    print(f"  True Positives  (attacks caught)  : {tp:,}")
    print(f"  False Negatives (attacks missed)  : {fn:,}")
    print(f"  False Positives (benign flagged)  : {fp:,}")
    print(f"  True Negatives  (benign correct)  : {tn:,}")
    print(f"{'='*60}")
    print(f"  Detection Rate  (Recall)  : {tpr*100:.1f}%")
    print(f"  False Alarm Rate          : {fpr*100:.1f}%")
    print(f"  Precision                 : {precision*100:.1f}%")
    print(f"  ROC-AUC                   : {auc:.4f}")
    print(f"{'='*60}")

    # Per attack-type detection breakdown
    print(f"\n  Detection by Attack Type:")
    print(f"  {'Attack Type':<20} {'Total':>7} {'Caught':>7} {'Rate':>7}")
    print(f"  {'-'*45}")
    df['predicted_anomaly'] = y_pred
    attacks = df[df['is_attack'] == 1]
    for atype in attacks['app_type'].unique():
        subset = attacks[attacks['app_type'] == atype]
        caught = subset['predicted_anomaly'].sum()
        total  = len(subset)
        rate   = caught / total * 100
        print(f"  {atype:<20} {total:>7,} {caught:>7,} {rate:>6.1f}%")

    # Save plot
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    fig.suptitle('Anomaly Detector — CIC-IDS-2017 Evaluation')

    axes[0].bar(['TP\n(Caught)', 'FN\n(Missed)', 'FP\n(False Alarm)', 'TN\n(Correct)'],
                [tp, fn, fp, tn],
                color=['green', 'red', 'orange', 'steelblue'])
    axes[0].set_title('Confusion Matrix Counts')
    axes[0].set_ylabel('Flow Count')

    norm_scores = 1 - (scores - scores.min()) / (scores.max() - scores.min() + 1e-9)
    benign_scores  = norm_scores[y_true == 0]
    attack_scores  = norm_scores[y_true == 1]
    axes[1].hist(benign_scores, bins=50, alpha=0.6,
                 color='steelblue', label='Benign', density=True)
    axes[1].hist(attack_scores, bins=50, alpha=0.6,
                 color='crimson', label='Attack', density=True)
    axes[1].set_title('Anomaly Score Distribution')
    axes[1].set_xlabel('Anomaly Score (higher = more suspicious)')
    axes[1].legend()

    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__),
                       'models', 'anomaly_eval_cicids.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=120)
    print(f"\n  Plot saved → {out}")

    return tpr, fpr, auc

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='flows_cicids.csv')
    parser.add_argument('--contamination', type=float, default=0.05)
    args = parser.parse_args()
    run(args.data, args.contamination)