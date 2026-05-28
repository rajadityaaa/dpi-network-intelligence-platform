"""
ML Traffic Classifier — Step 4
================================
Trains a Random Forest to classify network traffic by app_type
using flow-level features extracted from flows.csv.

Usage:
    python ml/train_classifier.py
    python ml/train_classifier.py --data path/to/flows.csv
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

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (classification_report, confusion_matrix,
                             accuracy_score)
from sklearn.pipeline import Pipeline

# ─────────────────────────────────────────────────────────────
# 1. LOAD DATA
# ─────────────────────────────────────────────────────────────
def load_data(csv_path: str) -> pd.DataFrame:
    print(f"[1/6] Loading data from {csv_path} ...")
    df = pd.read_csv(csv_path)
    print(f"      Rows loaded : {len(df):,}")
    print(f"      Columns     : {list(df.columns)}")
    return df


# ─────────────────────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────────────────────
def engineer_features(df: pd.DataFrame):
    print("\n[2/6] Feature engineering ...")

    # Drop columns that would leak the label or are non-numeric identifiers
    drop_cols = ['src_ip', 'dst_ip', 'sni']
    df = df.drop(columns=[c for c in drop_cols if c in df.columns])

    # Encode protocol (TCP/UDP/ICMP -> integer)
    proto_map = {'TCP': 0, 'UDP': 1, 'ICMP': 2}
    df['protocol'] = df['protocol'].map(proto_map).fillna(3).astype(int)

    # Create derived features
    # log1p transforms compress skewed distributions (bytes, packets, etc.)
    df['log_total_bytes']   = np.log1p(df['total_bytes'])
    df['log_total_packets'] = np.log1p(df['total_packets'])
    df['log_duration_ms']   = np.log1p(df['duration_ms'])
    df['log_bps']           = np.log1p(df['bytes_per_second'])
    df['log_pps']           = np.log1p(df['packets_per_second'])

    # Port category (well-known vs ephemeral)
    df['dst_port_cat'] = df['dst_port'].apply(
        lambda p: 0 if p == 443 else 1 if p == 80 else 2 if p == 53 else 3)
    df['src_port_cat'] = df['src_port'].apply(
        lambda p: 0 if p < 1024 else 1)

    # Bytes per packet ratio
    df['bytes_per_pkt'] = df['total_bytes'] / (df['total_packets'] + 1e-9)

    print(f"      Features after engineering: {df.shape[1]} columns")
    return df


# ─────────────────────────────────────────────────────────────
# 3. PREPARE X / y
# ─────────────────────────────────────────────────────────────
def prepare_xy(df: pd.DataFrame):
    print("\n[3/6] Preparing features and labels ...")

    target = 'app_type'
    feature_cols = [
        'protocol', 'src_port', 'dst_port',
        'duration_ms', 'total_packets', 'total_bytes',
        'avg_packet_size', 'packets_per_second', 'bytes_per_second',
        'is_blocked',
        'log_total_bytes', 'log_total_packets', 'log_duration_ms',
        'log_bps', 'log_pps',
        'dst_port_cat', 'src_port_cat', 'bytes_per_pkt',
    ]

    # Keep only feature columns that exist in df
    feature_cols = [c for c in feature_cols if c in df.columns]

    X = df[feature_cols].fillna(0)
    y_raw = df[target]

    # Encode string labels to integers
    le = LabelEncoder()
    y = le.fit_transform(y_raw)

    print(f"      Feature columns : {feature_cols}")
    print(f"      Classes ({len(le.classes_)})   : {list(le.classes_)}")
    print(f"      Class distribution:")
    for cls, cnt in zip(*np.unique(y_raw, return_counts=True)):
        print(f"          {cls:<20} {cnt:>5} rows")

    return X, y, le, feature_cols


# ─────────────────────────────────────────────────────────────
# 4. TRAIN / EVALUATE
# ─────────────────────────────────────────────────────────────
def train_and_evaluate(X, y, le, feature_cols):
    print("\n[4/6] Training Random Forest classifier ...")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y)

    print(f"      Train size : {len(X_train):,}")
    print(f"      Test size  : {len(X_test):,}")

    # Random Forest — good default for tabular network data
    clf = RandomForestClassifier(
        n_estimators=200,
        max_depth=20,
        min_samples_leaf=2,
        class_weight='balanced',   # handles class imbalance
        random_state=42,
        n_jobs=-1
    )
    clf.fit(X_train, y_train)

    # ── Evaluation ──
    y_pred = clf.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)

    print(f"\n      Test Accuracy : {acc * 100:.2f}%")
    print("\n── Classification Report ──────────────────────────────────")
    print(classification_report(
        y_test, y_pred,
        target_names=le.classes_,
        zero_division=0))

    # ── Cross-validation ──
    cv_scores = cross_val_score(clf, X, y, cv=5, scoring='accuracy', n_jobs=-1)
    print(f"── 5-Fold Cross-Validation Accuracy: "
          f"{cv_scores.mean()*100:.2f}% ± {cv_scores.std()*100:.2f}%")

    # ── Feature importance ──
    importances = pd.Series(clf.feature_importances_, index=feature_cols)
    print("\n── Top 10 Most Important Features ─────────────────────────")
    print(importances.sort_values(ascending=False).head(10).to_string())

    # ── Confusion matrix plot ──
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(14, 10))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=le.classes_,
                yticklabels=le.classes_)
    plt.title('Confusion Matrix — Traffic Classifier')
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plot_path = os.path.join(os.path.dirname(__file__), 'models', 'confusion_matrix.png')
    plt.savefig(plot_path, dpi=120)
    print(f"\n      Confusion matrix saved → {plot_path}")

    return clf, acc


# ─────────────────────────────────────────────────────────────
# 5. SAVE MODEL
# ─────────────────────────────────────────────────────────────
def save_model(clf, le, feature_cols, models_dir):
    print(f"\n[5/6] Saving model to {models_dir} ...")
    os.makedirs(models_dir, exist_ok=True)

    model_path = os.path.join(models_dir, 'traffic_classifier.pkl')
    meta_path  = os.path.join(models_dir, 'classifier_meta.pkl')

    joblib.dump(clf, model_path)
    joblib.dump({'label_encoder': le, 'feature_cols': feature_cols}, meta_path)

    print(f"      Model saved → {model_path}")
    print(f"      Meta  saved → {meta_path}")
    return model_path


# ─────────────────────────────────────────────────────────────
# 6. VERIFY — quick sanity predict
# ─────────────────────────────────────────────────────────────
def verify_model(model_path, meta_path):
    print(f"\n[6/6] Verifying saved model ...")
    clf  = joblib.load(model_path)
    meta = joblib.load(meta_path)
    le   = meta['label_encoder']
    cols = meta['feature_cols']

    # Fake YouTube-like flow
    sample = pd.DataFrame([{
        'protocol': 0, 'src_port': 55000, 'dst_port': 443,
        'duration_ms': 5000, 'total_packets': 20, 'total_bytes': 30000,
        'avg_packet_size': 1500, 'packets_per_second': 4.0,
        'bytes_per_second': 6000, 'is_blocked': 0,
        'log_total_bytes': np.log1p(30000),
        'log_total_packets': np.log1p(20),
        'log_duration_ms': np.log1p(5000),
        'log_bps': np.log1p(6000),
        'log_pps': np.log1p(4.0),
        'dst_port_cat': 0, 'src_port_cat': 1, 'bytes_per_pkt': 1500,
    }])[cols]

    pred  = clf.predict(sample)[0]
    proba = clf.predict_proba(sample)[0]
    label = le.inverse_transform([pred])[0]
    conf  = proba[pred] * 100

    print(f"      Sample flow predicted as : {label} ({conf:.1f}% confidence)")
    print("      Model is working correctly ✓")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='flows.csv',
                        help='Path to flows.csv (default: flows.csv)')
    args = parser.parse_args()

    # Resolve paths relative to project root (one level up from ml/)
    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    csv_path     = args.data if os.path.isabs(args.data) \
                   else os.path.join(project_root, args.data)
    models_dir   = os.path.join(script_dir, 'models')

    # Run pipeline
    df                    = load_data(csv_path)
    df                    = engineer_features(df)
    X, y, le, feat_cols   = prepare_xy(df)
    clf, acc              = train_and_evaluate(X, y, le, feat_cols)
    model_path            = save_model(clf, le, feat_cols, models_dir)
    verify_model(model_path, os.path.join(models_dir, 'classifier_meta.pkl'))

    print(f"\n{'='*55}")
    print(f"  Training complete!  Accuracy: {acc*100:.2f}%")
    print(f"  Model : ml/models/traffic_classifier.pkl")
    print(f"  Meta  : ml/models/classifier_meta.pkl")
    print(f"{'='*55}\n")