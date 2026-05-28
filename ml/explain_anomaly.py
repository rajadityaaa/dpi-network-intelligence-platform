"""
explain_anomaly.py — Step 5 (SHAP explainer)
==============================================
Explains WHY a specific flow was flagged as anomalous using SHAP values.

Usage:
    python ml/explain_anomaly.py                     # explains top anomaly
    python ml/explain_anomaly.py --row 42            # explains row 42
    python ml/explain_anomaly.py --top 5             # explains top 5 anomalies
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

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("[Warning] shap not installed. Run: pip install shap")


# ─────────────────────────────────────────────────────────────
# Load model + data
# ─────────────────────────────────────────────────────────────
def load_everything(project_root: str):
    models_dir    = os.path.join(project_root, 'ml', 'models')
    model_path    = os.path.join(models_dir, 'anomaly_detector.pkl')
    csv_path      = os.path.join(project_root, 'flows_with_anomalies.csv')

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found: {model_path}\n"
            "Run ml/anomaly_detector.py first.")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(
            f"CSV not found: {csv_path}\n"
            "Run ml/anomaly_detector.py first.")

    saved      = joblib.load(model_path)
    model      = saved['model']
    feat_cols  = saved['feature_cols']
    df         = pd.read_csv(csv_path)

    return model, feat_cols, df


# ─────────────────────────────────────────────────────────────
# Explain one row with SHAP
# ─────────────────────────────────────────────────────────────
def explain_row(row_idx: int, df: pd.DataFrame, model, feat_cols: list,
                models_dir: str):

    if row_idx >= len(df):
        print(f"Row {row_idx} out of range (max {len(df)-1})")
        return

    row = df.iloc[[row_idx]]

    # Fill any missing engineered columns
    import numpy as np
    for col in feat_cols:
        if col not in row.columns:
            row[col] = 0

    X        = row[feat_cols].fillna(0).values
    scaler   = model.named_steps['scaler']
    iforest  = model.named_steps['iforest']
    X_scaled = scaler.transform(X)

    score  = row['anomaly_score'].values[0]
    label  = row['anomaly_label'].values[0]
    app    = row.get('app_type', pd.Series(['?'])).values[0]
    sni    = row.get('sni', pd.Series(['?'])).values[0]

    print(f"\n{'='*60}")
    print(f"  ANOMALY EXPLANATION — Row {row_idx}")
    print(f"{'='*60}")
    print(f"  App type      : {app}")
    print(f"  SNI / domain  : {sni}")
    print(f"  Anomaly score : {score:.4f}  ({label})")
    print(f"  Total packets : {int(row['total_packets'].values[0])}")
    print(f"  Total bytes   : {int(row['total_bytes'].values[0])}")
    print(f"  Duration ms   : {int(row['duration_ms'].values[0])}")
    print()

    if not SHAP_AVAILABLE:
        # Fallback: show feature values ranked by deviation from mean
        X_full   = df[feat_cols].fillna(0)
        means    = X_full.mean()
        stds     = X_full.std().replace(0, 1)
        z_scores = ((row[feat_cols].fillna(0).iloc[0] - means) / stds).abs()
        z_sorted = z_scores.sort_values(ascending=False)

        print("  Top features driving anomaly (z-score from mean):")
        print(f"  {'Feature':<25} {'Value':>12} {'Z-score':>8}")
        print(f"  {'-'*48}")
        for feat, z in z_sorted.head(8).items():
            val = row[feat].values[0]
            print(f"  {feat:<25} {val:>12.2f} {z:>8.2f}")
        print(f"{'='*60}\n")
        return

    # ── SHAP explanation ──
    # Use TreeExplainer on the IsolationForest
    explainer   = shap.TreeExplainer(iforest)
    shap_values = explainer.shap_values(X_scaled)

    if isinstance(shap_values, list):
        sv = shap_values[0][0]
    else:
        sv = shap_values[0]

    # Pair feature names with SHAP values
    shap_df = pd.DataFrame({
        'feature'    : feat_cols,
        'value'      : X[0],
        'shap_value' : sv,
    }).sort_values('shap_value', key=abs, ascending=False)

    print("  Top features driving this anomaly (SHAP):")
    print(f"  {'Feature':<25} {'Value':>12} {'SHAP':>10}  Direction")
    print(f"  {'-'*60}")
    for _, r in shap_df.head(8).iterrows():
        direction = '▲ pushes anomalous' if r['shap_value'] > 0 \
                    else '▼ pushes normal'
        print(f"  {r['feature']:<25} {r['value']:>12.2f} "
              f"{r['shap_value']:>10.4f}  {direction}")
    print(f"{'='*60}\n")

    # ── SHAP bar plot ──
    plt.figure(figsize=(10, 5))
    colors = ['crimson' if v > 0 else 'steelblue' for v in shap_df['shap_value'].head(10)]
    plt.barh(shap_df['feature'].head(10)[::-1],
             shap_df['shap_value'].head(10)[::-1],
             color=colors[::-1])
    plt.axvline(0, color='black', linewidth=0.8)
    plt.title(f'SHAP Explanation — Row {row_idx} ({label}, score={score:.3f})')
    plt.xlabel('SHAP value  (positive = more anomalous)')
    plt.tight_layout()

    plot_path = os.path.join(models_dir, f'shap_row_{row_idx}.png')
    plt.savefig(plot_path, dpi=120)
    print(f"  SHAP plot saved → {plot_path}\n")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--row', type=int, default=None,
                        help='Explain a specific row index')
    parser.add_argument('--top', type=int, default=1,
                        help='Explain top N anomalies (default: 1)')
    args = parser.parse_args()

    script_dir   = os.path.dirname(os.path.abspath(__file__))
    project_root = os.path.dirname(script_dir)
    models_dir   = os.path.join(project_root, 'ml', 'models')

    model, feat_cols, df = load_everything(project_root)

    if args.row is not None:
        # Explain a specific row
        explain_row(args.row, df, model, feat_cols, models_dir)
    else:
        # Explain top N anomalies by score
        anomalies = df[df['anomaly_label'] == 'ANOMALY'] \
                      .nlargest(args.top, 'anomaly_score')
        print(f"\nExplaining top {args.top} anomalous flow(s)...")
        for row_idx in anomalies.index[:args.top]:
            explain_row(row_idx, df, model, feat_cols, models_dir)