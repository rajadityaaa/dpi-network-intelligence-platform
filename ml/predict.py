"""
predict.py — Classify a single network flow using the trained model.

Usage:
    python ml/predict.py
    python ml/predict.py --src-port 55000 --dst-port 443 --bytes 30000 --packets 20 --duration 5000
"""

import os
import argparse
import numpy as np
import pandas as pd
import joblib


def load_model(models_dir: str):
    """Load classifier and metadata from disk."""
    model_path = os.path.join(models_dir, 'traffic_classifier.pkl')
    meta_path  = os.path.join(models_dir, 'classifier_meta.pkl')

    if not os.path.exists(model_path):
        raise FileNotFoundError(
            f"Model not found at {model_path}\n"
            "Run ml/train_classifier.py first.")

    clf  = joblib.load(model_path)
    meta = joblib.load(meta_path)
    return clf, meta['label_encoder'], meta['feature_cols']


def build_features(flow: dict, feature_cols: list) -> pd.DataFrame:
    """
    Convert a raw flow dict into a feature DataFrame
    matching what the model was trained on.

    Required keys in flow:
        protocol        : 'TCP', 'UDP', or 'ICMP'
        src_port        : int
        dst_port        : int
        duration_ms     : int   (0 if unknown)
        total_packets   : int
        total_bytes     : int
        avg_packet_size : float (bytes / packets)
        packets_per_second : float
        bytes_per_second   : float
        is_blocked      : 0 or 1
    """
    proto_map = {'TCP': 0, 'UDP': 1, 'ICMP': 2}
    proto = proto_map.get(str(flow.get('protocol', 'TCP')).upper(), 3)

    total_packets = float(flow.get('total_packets', 1))
    total_bytes   = float(flow.get('total_bytes', 0))
    duration_ms   = float(flow.get('duration_ms', 0))
    bps           = float(flow.get('bytes_per_second', 0))
    pps           = float(flow.get('packets_per_second', 0))
    dst_port      = int(flow.get('dst_port', 443))
    src_port      = int(flow.get('src_port', 50000))

    row = {
        'protocol'          : proto,
        'src_port'          : src_port,
        'dst_port'          : dst_port,
        'duration_ms'       : duration_ms,
        'total_packets'     : total_packets,
        'total_bytes'       : total_bytes,
        'avg_packet_size'   : float(flow.get('avg_packet_size',
                                             total_bytes / max(total_packets, 1))),
        'packets_per_second': pps,
        'bytes_per_second'  : bps,
        'is_blocked'        : int(flow.get('is_blocked', 0)),
        'log_total_bytes'   : np.log1p(total_bytes),
        'log_total_packets' : np.log1p(total_packets),
        'log_duration_ms'   : np.log1p(duration_ms),
        'log_bps'           : np.log1p(bps),
        'log_pps'           : np.log1p(pps),
        'dst_port_cat'      : 0 if dst_port == 443 else
                              1 if dst_port == 80  else
                              2 if dst_port == 53  else 3,
        'src_port_cat'      : 0 if src_port < 1024 else 1,
        'bytes_per_pkt'     : total_bytes / max(total_packets, 1),
    }

    return pd.DataFrame([row])[feature_cols]


def predict_flow(flow: dict, models_dir: str = None) -> dict:
    """
    Classify a single flow dict.

    Returns:
        {
            'predicted_app'  : str,   # e.g. 'YouTube'
            'confidence'     : float, # 0.0 – 1.0
            'top3'           : [ ('YouTube', 0.82), ('HTTPS', 0.10), ... ]
        }
    """
    if models_dir is None:
        script_dir = os.path.dirname(os.path.abspath(__file__))
        models_dir = os.path.join(script_dir, 'models')

    clf, le, feature_cols = load_model(models_dir)
    X     = build_features(flow, feature_cols)
    pred  = clf.predict(X)[0]
    proba = clf.predict_proba(X)[0]

    label      = le.inverse_transform([pred])[0]
    confidence = float(proba[pred])

    # Top-3 predictions
    top3_idx = np.argsort(proba)[::-1][:3]
    top3 = [(le.inverse_transform([i])[0], float(proba[i])) for i in top3_idx]

    return {
        'predicted_app' : label,
        'confidence'    : confidence,
        'top3'          : top3,
    }


def print_result(flow: dict, result: dict):
    print("\n" + "="*50)
    print("  FLOW CLASSIFICATION RESULT")
    print("="*50)
    print(f"  Input flow:")
    print(f"    Protocol  : {flow.get('protocol','TCP')}")
    print(f"    Src port  : {flow.get('src_port','?')}")
    print(f"    Dst port  : {flow.get('dst_port','?')}")
    print(f"    Packets   : {flow.get('total_packets','?')}")
    print(f"    Bytes     : {flow.get('total_bytes','?')}")
    print(f"    Duration  : {flow.get('duration_ms','?')} ms")
    print()
    print(f"  Predicted App : {result['predicted_app']}")
    print(f"  Confidence    : {result['confidence']*100:.1f}%")
    print()
    print("  Top-3 predictions:")
    for rank, (app, prob) in enumerate(result['top3'], 1):
        bar = '█' * int(prob * 20)
        print(f"    {rank}. {app:<20} {prob*100:5.1f}%  {bar}")
    print("="*50 + "\n")


# ─────────────────────────────────────────────────────────────
# MAIN — demo predictions
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Classify a network flow')
    parser.add_argument('--protocol',  default='TCP')
    parser.add_argument('--src-port',  type=int,   default=55000)
    parser.add_argument('--dst-port',  type=int,   default=443)
    parser.add_argument('--packets',   type=int,   default=20)
    parser.add_argument('--bytes',     type=int,   default=30000)
    parser.add_argument('--duration',  type=int,   default=5000)
    args = parser.parse_args()

    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_dir = os.path.join(script_dir, 'models')

    # ── Demo flows ──
    demo_flows = [
        {
            'label': 'YouTube HTTPS stream',
            'flow': {
                'protocol': 'TCP', 'src_port': 55000, 'dst_port': 443,
                'duration_ms': 8000, 'total_packets': 25, 'total_bytes': 45000,
                'avg_packet_size': 1800, 'packets_per_second': 3.1,
                'bytes_per_second': 5625, 'is_blocked': 0,
            }
        },
        {
            'label': 'DNS query',
            'flow': {
                'protocol': 'UDP', 'src_port': 54321, 'dst_port': 53,
                'duration_ms': 0, 'total_packets': 1, 'total_bytes': 68,
                'avg_packet_size': 68, 'packets_per_second': 1000,
                'bytes_per_second': 68000, 'is_blocked': 0,
            }
        },
        {
            'label': 'CLI custom flow',
            'flow': {
                'protocol': args.protocol,
                'src_port': args.src_port, 'dst_port': args.dst_port,
                'duration_ms': args.duration,
                'total_packets': args.packets, 'total_bytes': args.bytes,
                'avg_packet_size': args.bytes / max(args.packets, 1),
                'packets_per_second': args.packets / max(args.duration/1000, 0.001),
                'bytes_per_second':   args.bytes   / max(args.duration/1000, 0.001),
                'is_blocked': 0,
            }
        },
    ]

    for demo in demo_flows:
        print(f"\n── Classifying: {demo['label']} ──")
        result = predict_flow(demo['flow'], models_dir)
        print_result(demo['flow'], result)