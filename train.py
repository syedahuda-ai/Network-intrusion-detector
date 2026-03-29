"""
Network Intrusion Detection System — Training Script
Author: Data Science Project
Dataset: KDD Cup 1999
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, roc_auc_score, f1_score
)
from sklearn.pipeline import Pipeline
import warnings
warnings.filterwarnings("ignore")

# ── Column names for KDD Cup dataset ─────────────────────────────────────────
KDD_COLUMNS = [
    "duration", "protocol_type", "service", "flag", "src_bytes",
    "dst_bytes", "land", "wrong_fragment", "urgent", "hot",
    "num_failed_logins", "logged_in", "num_compromised", "root_shell",
    "su_attempted", "num_root", "num_file_creations", "num_shells",
    "num_access_files", "num_outbound_cmds", "is_host_login",
    "is_guest_login", "count", "srv_count", "serror_rate",
    "srv_serror_rate", "rerror_rate", "srv_rerror_rate", "same_srv_rate",
    "diff_srv_rate", "srv_diff_host_rate", "dst_host_count",
    "dst_host_srv_count", "dst_host_same_srv_rate", "dst_host_diff_srv_rate",
    "dst_host_same_src_port_rate", "dst_host_srv_diff_host_rate",
    "dst_host_serror_rate", "dst_host_srv_serror_rate", "dst_host_rerror_rate",
    "dst_host_srv_rerror_rate", "label"
]

# Attack categories mapping
ATTACK_CATEGORIES = {
    'normal': 'Normal',
    # DoS attacks
    'back': 'DoS', 'land': 'DoS', 'neptune': 'DoS', 'pod': 'DoS',
    'smurf': 'DoS', 'teardrop': 'DoS', 'apache2': 'DoS', 'udpstorm': 'DoS',
    'processtable': 'DoS', 'mailbomb': 'DoS',
    # Probe attacks
    'ipsweep': 'Probe', 'nmap': 'Probe', 'portsweep': 'Probe',
    'satan': 'Probe', 'mscan': 'Probe', 'saint': 'Probe',
    # R2L attacks
    'ftp_write': 'R2L', 'guess_passwd': 'R2L', 'imap': 'R2L',
    'multihop': 'R2L', 'phf': 'R2L', 'spy': 'R2L', 'warezclient': 'R2L',
    'warezmaster': 'R2L', 'xlock': 'R2L', 'xsnoop': 'R2L',
    'snmpguess': 'R2L', 'snmpgetattack': 'R2L', 'httptunnel': 'R2L',
    'sendmail': 'R2L', 'named': 'R2L',
    # U2R attacks
    'buffer_overflow': 'U2R', 'loadmodule': 'U2R', 'perl': 'U2R',
    'rootkit': 'U2R', 'xterm': 'U2R', 'ps': 'U2R',
    'sqlattack': 'U2R', 'worm': 'U2R',
}


def load_data(filepath: str) -> pd.DataFrame:
    """Load KDD Cup dataset from local file or use synthetic demo data."""
    if os.path.exists(filepath):
        print(f"[✓] Loading dataset from {filepath}")
        df = pd.read_csv(filepath, names=KDD_COLUMNS)
    else:
        print("[!] Dataset not found — generating synthetic demo data...")
        df = generate_synthetic_data(n_samples=50000)
    return df


def generate_synthetic_data(n_samples: int = 50000) -> pd.DataFrame:
    """
    Generate realistic synthetic KDD-like data for demo/testing.
    Mirrors the statistical distributions of the real dataset.
    """
    np.random.seed(42)
    n = n_samples

    protocols = np.random.choice(['tcp', 'udp', 'icmp'], n, p=[0.6, 0.3, 0.1])
    services  = np.random.choice(
        ['http', 'ftp', 'smtp', 'ssh', 'dns', 'private', 'other'], n,
        p=[0.35, 0.10, 0.10, 0.10, 0.10, 0.15, 0.10]
    )
    flags = np.random.choice(
        ['SF', 'S0', 'REJ', 'RSTO', 'SH', 'RSTR', 'S1', 'S2', 'OTH'], n,
        p=[0.65, 0.15, 0.07, 0.04, 0.03, 0.02, 0.02, 0.01, 0.01]
    )

    # Labels: ~60% normal, ~40% attacks
    label_pool = (['normal'] * 60 +
                  ['neptune'] * 15 + ['smurf'] * 8 + ['ipsweep'] * 5 +
                  ['portsweep'] * 3 + ['satan'] * 2 + ['back'] * 2 +
                  ['teardrop'] * 2 + ['buffer_overflow'] * 1 +
                  ['warezmaster'] * 1 + ['guess_passwd'] * 1)
    labels = np.random.choice(label_pool, n)

    df = pd.DataFrame({
        'duration':              np.abs(np.random.exponential(5, n)).astype(int),
        'protocol_type':         protocols,
        'service':               services,
        'flag':                  flags,
        'src_bytes':             np.abs(np.random.lognormal(6, 2, n)).astype(int),
        'dst_bytes':             np.abs(np.random.lognormal(5, 2, n)).astype(int),
        'land':                  np.random.randint(0, 2, n),
        'wrong_fragment':        np.random.poisson(0.02, n),
        'urgent':                np.random.poisson(0.001, n),
        'hot':                   np.random.poisson(0.3, n),
        'num_failed_logins':     np.random.poisson(0.01, n),
        'logged_in':             np.random.randint(0, 2, n),
        'num_compromised':       np.random.poisson(0.01, n),
        'root_shell':            np.random.randint(0, 2, n),
        'su_attempted':          np.random.randint(0, 2, n),
        'num_root':              np.random.poisson(0.02, n),
        'num_file_creations':    np.random.poisson(0.02, n),
        'num_shells':            np.random.poisson(0.002, n),
        'num_access_files':      np.random.poisson(0.01, n),
        'num_outbound_cmds':     np.zeros(n, dtype=int),
        'is_host_login':         np.zeros(n, dtype=int),
        'is_guest_login':        np.random.randint(0, 2, n),
        'count':                 np.random.randint(1, 512, n),
        'srv_count':             np.random.randint(1, 512, n),
        'serror_rate':           np.random.uniform(0, 1, n).round(2),
        'srv_serror_rate':       np.random.uniform(0, 1, n).round(2),
        'rerror_rate':           np.random.uniform(0, 1, n).round(2),
        'srv_rerror_rate':       np.random.uniform(0, 1, n).round(2),
        'same_srv_rate':         np.random.uniform(0, 1, n).round(2),
        'diff_srv_rate':         np.random.uniform(0, 1, n).round(2),
        'srv_diff_host_rate':    np.random.uniform(0, 1, n).round(2),
        'dst_host_count':        np.random.randint(1, 256, n),
        'dst_host_srv_count':    np.random.randint(1, 256, n),
        'dst_host_same_srv_rate':    np.random.uniform(0, 1, n).round(2),
        'dst_host_diff_srv_rate':    np.random.uniform(0, 1, n).round(2),
        'dst_host_same_src_port_rate': np.random.uniform(0, 1, n).round(2),
        'dst_host_srv_diff_host_rate': np.random.uniform(0, 1, n).round(2),
        'dst_host_serror_rate':      np.random.uniform(0, 1, n).round(2),
        'dst_host_srv_serror_rate':  np.random.uniform(0, 1, n).round(2),
        'dst_host_rerror_rate':      np.random.uniform(0, 1, n).round(2),
        'dst_host_srv_rerror_rate':  np.random.uniform(0, 1, n).round(2),
        'label':                 labels,
    })
    return df


def preprocess(df: pd.DataFrame):
    """Encode categoricals, create binary + multi-class targets, scale features."""
    df = df.copy()

    # Strip trailing dots from labels (KDD artifact)
    df['label'] = df['label'].str.replace(r'\.$', '', regex=True)

    # Binary target: 0 = normal, 1 = attack
    df['binary_label'] = (df['label'] != 'normal').astype(int)

    # Multi-class target: Normal / DoS / Probe / R2L / U2R
    df['attack_category'] = df['label'].map(
        lambda x: ATTACK_CATEGORIES.get(x, 'Other')
    )

    # Encode categoricals
    le = LabelEncoder()
    for col in ['protocol_type', 'service', 'flag']:
        df[col] = le.fit_transform(df[col].astype(str))

    feature_cols = [c for c in df.columns
                    if c not in ('label', 'binary_label', 'attack_category')]
    X = df[feature_cols].values

    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    y_binary = df['binary_label'].values
    y_multi  = LabelEncoder().fit_transform(df['attack_category'])

    return X_scaled, y_binary, y_multi, feature_cols, scaler


def train_and_evaluate(X, y, model_name: str, model):
    """Train model, evaluate, and return results dict."""
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"\n[→] Training {model_name}...")
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    f1     = f1_score(y_test, y_pred, average='weighted')

    try:
        proba = model.predict_proba(X_test)
        if proba.shape[1] == 2:
            auc = roc_auc_score(y_test, proba[:, 1])
        else:
            auc = roc_auc_score(y_test, proba, multi_class='ovr', average='weighted')
    except Exception:
        auc = None

    print(f"   Accuracy : {acc:.4f}")
    print(f"   F1 Score : {f1:.4f}")
    if auc:
        print(f"   ROC-AUC  : {auc:.4f}")
    print("\n" + classification_report(y_test, y_pred))

    return {
        'model': model,
        'accuracy': acc,
        'f1': f1,
        'auc': auc,
        'X_test': X_test,
        'y_test': y_test,
        'y_pred': y_pred,
        'cm': confusion_matrix(y_test, y_pred),
    }


def save_artifacts(model, scaler, feature_cols, output_dir='models'):
    """Persist model, scaler and feature list."""
    os.makedirs(output_dir, exist_ok=True)
    joblib.dump(model,   os.path.join(output_dir, 'ids_model.pkl'))
    joblib.dump(scaler,  os.path.join(output_dir, 'scaler.pkl'))
    joblib.dump(feature_cols, os.path.join(output_dir, 'feature_cols.pkl'))
    print(f"\n[✓] Artifacts saved to ./{output_dir}/")


def plot_confusion_matrix(cm, title, output_dir='models'):
    plt.figure(figsize=(6, 5))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
    plt.title(title)
    plt.ylabel('True Label')
    plt.xlabel('Predicted Label')
    plt.tight_layout()
    os.makedirs(output_dir, exist_ok=True)
    plt.savefig(os.path.join(output_dir, 'confusion_matrix.png'), dpi=150)
    plt.close()
    print(f"[✓] Confusion matrix saved.")


def main():
    print("=" * 60)
    print("  Network Intrusion Detection System — Training")
    print("=" * 60)

    df = load_data('data/kddcup.data_10_percent.csv')
    print(f"[✓] Dataset shape: {df.shape}")
    print(f"    Label distribution:\n{df['label'].value_counts().head(10)}\n")

    X, y_binary, y_multi, feature_cols, scaler = preprocess(df)
    print(f"[✓] Features: {len(feature_cols)}  |  Samples: {len(X)}")

    # Binary classifier (primary model)
    rf = RandomForestClassifier(
        n_estimators=200, max_depth=20, min_samples_split=5,
        n_jobs=-1, random_state=42, class_weight='balanced'
    )
    binary_results = train_and_evaluate(X, y_binary, "Random Forest (Binary)", rf)

    # Multi-class classifier
    gb = GradientBoostingClassifier(
        n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42
    )
    multi_results = train_and_evaluate(X, y_multi, "Gradient Boosting (Multi-class)", gb)

    # Save best binary model
    save_artifacts(binary_results['model'], scaler, feature_cols)
    plot_confusion_matrix(binary_results['cm'], "Binary Classification — Confusion Matrix")

    print("\n[✓] Training complete. Run `python src/app.py` to start the web server.")


if __name__ == '__main__':
    main()
