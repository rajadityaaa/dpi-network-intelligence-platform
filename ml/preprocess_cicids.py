"""
ml/preprocess_cicids.py
========================
Converts CIC-IDS-2017 CSV files into the flows.csv format
that train_classifier.py and anomaly_detector.py expect.

Usage:
    python ml/preprocess_cicids.py --input data/cicids2017/MachineLearningCVE/
    python ml/preprocess_cicids.py --input data/cicids2017/MachineLearningCVE/ --output flows_cicids.csv
"""

import os
import argparse
import glob
import pandas as pd
import numpy as np

# ─────────────────────────────────────────────────────────────
# Map CIC labels → your app_type
# ─────────────────────────────────────────────────────────────
def map_label_to_apptype(row):
    label = str(row['cic_label']).strip().upper()
    port  = 0
    try:
        port = int(float(row['dst_port']))
    except Exception:
        pass

    if label == 'BENIGN':
        if port == 443:            return 'HTTPS'
        if port == 80:             return 'HTTP'
        if port == 53:             return 'DNS'
        if port == 22:             return 'SSH'
        if port in (25, 587, 465): return 'SMTP'
        return 'HTTPS'

    if 'DDOS'       in label: return 'DDoS'
    if 'DOS'        in label: return 'DoS'
    if 'PORTSCAN'   in label: return 'PortScan'
    if 'BRUTE'      in label: return 'BruteForce'
    if 'PATATOR'    in label: return 'BruteForce'
    if 'BOT'        in label: return 'Botnet'
    if 'INFILTRAT'  in label: return 'Infiltration'
    if 'HEARTBLEED' in label: return 'Heartbleed'
    if 'WEB'        in label: return 'WebAttack'
    if 'XSS'        in label: return 'WebAttack'
    if 'SQL'        in label: return 'WebAttack'
    return 'Attack'


def map_protocol(p):
    try:
        p = int(float(p))
        if p == 6:  return 'TCP'
        if p == 17: return 'UDP'
        if p == 1:  return 'ICMP'
        return 'OTHER'
    except Exception:
        return 'TCP'


def find_column(df, candidates):
    """Find the first matching column name from a list of candidates."""
    for c in candidates:
        if c in df.columns:
            return c
    return None


# ─────────────────────────────────────────────────────────────
# Main preprocessing
# ─────────────────────────────────────────────────────────────
def preprocess(input_dir: str, output_path: str):
    all_files = glob.glob(os.path.join(input_dir, '*.csv'))
    if not all_files:
        print(f"[ERROR] No CSV files found in: {input_dir}")
        return

    print(f"Found {len(all_files)} CSV files")

    dfs = []
    for f in all_files:
        print(f"  Loading {os.path.basename(f)} ...")
        try:
            df = pd.read_csv(f, low_memory=False, encoding='utf-8',
                             on_bad_lines='skip')
            # Strip ALL column name spaces immediately after load
            df.columns = df.columns.str.strip()
            dfs.append(df)
            print(f"    -> {len(df):,} rows, {len(df.columns)} cols")
        except Exception as e:
            print(f"  SKIP {f}: {e}")

    if not dfs:
        print("[ERROR] No files loaded successfully.")
        return

    raw = pd.concat(dfs, ignore_index=True)
    print(f"\nTotal rows loaded: {len(raw):,}")
    raw.columns = raw.columns.str.strip()

    # Print actual column names for debugging
    print(f"\nActual columns in dataset: {list(raw.columns)}\n")

    # Show label distribution
    label_col = find_column(raw, ['Label', 'label', 'LABEL'])
    if label_col:
        print(f"CIC label counts:\n{raw[label_col].value_counts()}\n")
        raw = raw.rename(columns={label_col: 'cic_label'})
    else:
        print("[ERROR] No Label column found.")
        return

    # ── Smart column mapping — tries multiple possible names ──
    # src_port
    src_port_col = find_column(raw, ['Source Port', 'Src Port', 'src_port',
                                      'SrcPort', 'SourcePort', 'sport'])
    if src_port_col:
        raw = raw.rename(columns={src_port_col: 'src_port'})
        print(f"src_port  <- '{src_port_col}'")
    else:
        print(f"[WARN] src_port not found, defaulting to 0")
        raw['src_port'] = 0

    # dst_port
    dst_port_col = find_column(raw, ['Destination Port', 'Dst Port', 'dst_port',
                                      'DstPort', 'DestPort', 'dport'])
    if dst_port_col and dst_port_col != 'dst_port':
        raw = raw.rename(columns={dst_port_col: 'dst_port'})
        print(f"dst_port  <- '{dst_port_col}'")

    # protocol
    proto_col = find_column(raw, ['Protocol', 'protocol', 'Proto'])
    if proto_col:
        raw['protocol'] = raw[proto_col].apply(map_protocol)
        print(f"protocol  <- '{proto_col}'")
    else:
        raw['protocol'] = 'TCP'

    # duration
    dur_col = find_column(raw, ['Flow Duration', 'flow_duration', 'Duration'])
    if dur_col:
        raw['duration_ms'] = pd.to_numeric(
            raw[dur_col], errors='coerce').fillna(0) / 1000.0
        print(f"duration  <- '{dur_col}'")
    else:
        raw['duration_ms'] = 0

    # packets
    fwd_pkt_col = find_column(raw, ['Total Fwd Packets', 'Fwd Packets',
                                     'Total Fwd packets', 'fwd_packets'])
    bwd_pkt_col = find_column(raw, ['Total Backward Packets', 'Bwd Packets',
                                     'Total Bwd packets', 'bwd_packets'])
    fwd_pkts = pd.to_numeric(raw[fwd_pkt_col], errors='coerce').fillna(0) \
               if fwd_pkt_col else 0
    bwd_pkts = pd.to_numeric(raw[bwd_pkt_col], errors='coerce').fillna(0) \
               if bwd_pkt_col else 0
    raw['total_packets'] = fwd_pkts + bwd_pkts

    # bytes
    fwd_byt_col = find_column(raw, ['Total Length of Fwd Packets',
                                     'Fwd Packets Length Total',
                                     'Total Length of Fwd packets',
                                     'fwd_bytes'])
    bwd_byt_col = find_column(raw, ['Total Length of Bwd Packets',
                                     'Bwd Packets Length Total',
                                     'Total Length of Bwd packets',
                                     'bwd_bytes'])
    fwd_byts = pd.to_numeric(raw[fwd_byt_col], errors='coerce').fillna(0) \
               if fwd_byt_col else 0
    bwd_byts = pd.to_numeric(raw[bwd_byt_col], errors='coerce').fillna(0) \
               if bwd_byt_col else 0
    raw['total_bytes'] = fwd_byts + bwd_byts

    # throughput
    bps_col = find_column(raw, ['Flow Bytes/s', 'bytes_per_second',
                                  'Flow Byts/s', 'Bytes/s'])
    pps_col = find_column(raw, ['Flow Packets/s', 'packets_per_second',
                                  'Flow Pkts/s', 'Packets/s'])
    raw['bytes_per_second']   = pd.to_numeric(
        raw[bps_col], errors='coerce').fillna(0) if bps_col else 0
    raw['packets_per_second'] = pd.to_numeric(
        raw[pps_col], errors='coerce').fillna(0) if pps_col else 0

    # avg packet size
    avg_col = find_column(raw, ['Average Packet Size', 'Avg Packet Size',
                                  'avg_packet_size', 'Packet Length Mean'])
    if avg_col:
        raw['avg_packet_size'] = pd.to_numeric(
            raw[avg_col], errors='coerce').fillna(0)
    else:
        raw['avg_packet_size'] = raw['total_bytes'] / (raw['total_packets'] + 1e-9)

    # static fields
    raw['is_blocked'] = 0
    raw['src_ip']     = '0.0.0.0'
    raw['dst_ip']     = '0.0.0.0'
    raw['sni']        = ''

    # ── Map labels → app_type ──
    print("Mapping labels to app_type ...")
    raw['app_type'] = raw.apply(map_label_to_apptype, axis=1)

    # ── Select output columns ──
    out_cols = [
        'src_ip', 'dst_ip', 'src_port', 'dst_port',
        'protocol', 'app_type', 'sni',
        'duration_ms', 'total_packets', 'total_bytes',
        'avg_packet_size', 'packets_per_second', 'bytes_per_second',
        'is_blocked', 'cic_label',
    ]
    out_cols = [c for c in out_cols if c in raw.columns]
    out = raw[out_cols].copy()

    # ── Clean up ──
    out.replace([np.inf, -np.inf], np.nan, inplace=True)
    out.dropna(subset=['total_packets', 'total_bytes', 'duration_ms'],
               inplace=True)
    out = out[out['total_packets'] > 0]

    # Fix types
    for col in ['src_port', 'dst_port', 'total_packets', 'total_bytes']:
        if col in out.columns:
            out[col] = pd.to_numeric(
                out[col], errors='coerce').fillna(0).astype(int)

    print(f"\nRows after cleaning : {len(out):,}")
    print(f"\napp_type distribution:\n{out['app_type'].value_counts()}\n")

    out.to_csv(output_path, index=False)
    print(f"Saved -> {output_path}")
    print(f"\nNext steps:")
    print(f"  python ml/evaluate_cicids.py         --data {output_path}")
    print(f"  python ml/evaluate_anomaly_cicids.py --data {output_path}")


# ─────────────────────────────────────────────────────────────
# MAIN
# ─────────────────────────────────────────────────────────────
if __name__ == '__main__':
    parser = argparse.ArgumentParser(
        description='Preprocess CIC-IDS-2017 into flows.csv format')
    parser.add_argument('--input',  required=True,
                        help='Folder containing CIC-IDS-2017 CSV files')
    parser.add_argument('--output', default='flows_cicids.csv',
                        help='Output CSV path (default: flows_cicids.csv)')
    args = parser.parse_args()
    preprocess(args.input, args.output)