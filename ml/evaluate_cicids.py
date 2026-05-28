"""
ml/evaluate_cicids.py
======================
Retrains your classifier on CIC-IDS-2017 and reports full metrics.

Usage:
    python ml/evaluate_cicids.py --data flows_cicids.csv
"""

import os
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

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score, f1_score)

# ── same feature engineering as your train_classifier.py ──
def engineer_features(df):
    drop_cols = ['src_ip', 'dst_ip', 'sni', 'cic_label']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    proto_map = {'TCP': 0, 'UDP': 1, 'ICMP': 2}
    df['protocol'] = df['protocol'].map(proto_map).fillna(3).astype(int)

    df['log_total_bytes']   = np.log1p(df['total_bytes'])
    df['log_total_packets'] = np.log1p(df['total_packets'])
    df['log_duration_ms']   = np.log1p(df['duration_ms'])
    df['log_bps']           = np.log1p(df['bytes_per_second'])
    df['log_pps']           = np.log1p(df['packets_per_second'])
    df['dst_port_cat'] = df['dst_port'].apply(
        lambda p: 0 if p == 443 else 1 if p == 80 else 2 if p == 53 else 3)
    df['src_port_cat'] = df['src_port'].apply(lambda p: 0 if p < 1024 else 1)
    df['bytes_per_pkt'] = df['total_bytes'] / (df['total_packets'] + 1e-9)
    return df

FEATURE_COLS = [
    'protocol', 'src_port', 'dst_port',
    'duration_ms', 'total_packets', 'total_bytes',
    'avg_packet_size', 'packets_per_second', 'bytes_per_second',
    'is_blocked',
    'log_total_bytes', 'log_total_packets', 'log_duration_ms',
    'log_bps', 'log_pps',
    'dst_port_cat', 'src_port_cat', 'bytes_per_pkt',
]

def run(csv_path):
    print(f"Loading {csv_path} ...")
    df = pd.read_csv(csv_path, low_memory=False)
    print(f"Rows: {len(df):,}   Classes: {df['app_type'].nunique()}")

    df = engineer_features(df)
    feat = [c for c in FEATURE_COLS if c in df.columns]
    X = df[feat].fillna(0)
    le = LabelEncoder()
    y = le.fit_transform(df['app_type'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"\nTraining Random Forest on {len(X_train):,} flows ...")
    clf = RandomForestClassifier(
        n_estimators=200, max_depth=20,
        min_samples_leaf=2, class_weight='balanced',
        random_state=42, n_jobs=-1)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    macro_f1 = f1_score(y_test, y_pred, average='macro', zero_division=0)

    print(f"\n{'='*60}")
    print(f"  Test Accuracy  : {acc*100:.2f}%")
    print(f"  Macro F1 Score : {macro_f1*100:.2f}%")
    print(f"{'='*60}")
    print("\nPer-Class Report:")
    print(classification_report(y_test, y_pred,
          target_names=le.classes_, zero_division=0))

    # Cross-validation
    cv = cross_val_score(clf, X, y, cv=5, scoring='f1_macro', n_jobs=-1)
    print(f"5-Fold CV Macro-F1: {cv.mean()*100:.2f}% ± {cv.std()*100:.2f}%")

    # Confusion matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(14, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_, yticklabels=le.classes_)
    plt.title('Confusion Matrix — CIC-IDS-2017')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    out = os.path.join(os.path.dirname(__file__),
                       'models', 'confusion_matrix_cicids.png')
    os.makedirs(os.path.dirname(out), exist_ok=True)
    plt.savefig(out, dpi=120)
    print(f"\nConfusion matrix saved → {out}")

    # Save model
    model_path = os.path.join(os.path.dirname(__file__),
                              'models', 'traffic_classifier_cicids.pkl')
    joblib.dump({'model': clf, 'label_encoder': le,
                 'feature_cols': feat, 'accuracy': acc,
                 'macro_f1': macro_f1}, model_path)
    print(f"Model saved → {model_path}")
    return acc, macro_f1

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='flows_cicids.csv')
    args = parser.parse_args()
    run(args.data)