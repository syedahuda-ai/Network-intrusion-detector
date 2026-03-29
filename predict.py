"""
Inference module — loads trained model and predicts on new traffic records.
"""

import os
import joblib
import numpy as np
import pandas as pd

MODEL_DIR = os.path.join(os.path.dirname(__file__), '..', 'models')

_model        = None
_scaler       = None
_feature_cols = None


def _load():
    global _model, _scaler, _feature_cols
    if _model is None:
        _model        = joblib.load(os.path.join(MODEL_DIR, 'ids_model.pkl'))
        _scaler       = joblib.load(os.path.join(MODEL_DIR, 'scaler.pkl'))
        _feature_cols = joblib.load(os.path.join(MODEL_DIR, 'feature_cols.pkl'))


PROTOCOL_MAP = {'tcp': 0, 'udp': 1, 'icmp': 2}
SERVICE_MAP  = {'http': 0, 'ftp': 1, 'smtp': 2, 'ssh': 3, 'dns': 4,
                'private': 5, 'other': 6}
FLAG_MAP     = {'SF': 0, 'S0': 1, 'REJ': 2, 'RSTO': 3, 'SH': 4,
                'RSTR': 5, 'S1': 6, 'S2': 7, 'OTH': 8}

THREAT_LABELS = {0: 'Normal', 1: 'Intrusion Detected'}
THREAT_COLORS = {0: '#22c55e', 1: '#ef4444'}

ATTACK_TYPES = {
    'high_serror':   'DoS / SYN Flood',
    'high_rerror':   'Probe / Port Scan',
    'high_src':      'Data Exfiltration (R2L)',
    'root_shell':    'Privilege Escalation (U2R)',
    'generic':       'Unknown Attack',
}


def preprocess_record(record: dict) -> np.ndarray:
    """Convert a raw traffic record dict into a scaled feature vector."""
    _load()
    # Encode categoricals
    record = record.copy()
    record['protocol_type'] = PROTOCOL_MAP.get(str(record.get('protocol_type', 'tcp')).lower(), 0)
    record['service']       = SERVICE_MAP.get(str(record.get('service', 'other')).lower(), 6)
    record['flag']          = FLAG_MAP.get(str(record.get('flag', 'SF')).upper(), 0)

    row = [float(record.get(col, 0)) for col in _feature_cols]
    X = np.array(row).reshape(1, -1)
    return _scaler.transform(X)


def predict(record: dict) -> dict:
    """
    Returns:
        {
          'label':       'Normal' | 'Intrusion Detected',
          'is_attack':   bool,
          'confidence':  float (0–1),
          'attack_type': str,
          'color':       hex color,
        }
    """
    _load()
    X = preprocess_record(record)
    pred   = int(_model.predict(X)[0])
    proba  = _model.predict_proba(X)[0]
    conf   = float(proba[pred])

    attack_type = 'N/A'
    if pred == 1:
        attack_type = _classify_attack_type(record)

    return {
        'label':       THREAT_LABELS[pred],
        'is_attack':   bool(pred),
        'confidence':  round(conf * 100, 2),
        'attack_type': attack_type,
        'color':       THREAT_COLORS[pred],
    }


def predict_batch(records: list[dict]) -> list[dict]:
    return [predict(r) for r in records]


def _classify_attack_type(record: dict) -> str:
    se = float(record.get('serror_rate', 0))
    re = float(record.get('rerror_rate', 0))
    sb = float(record.get('src_bytes', 0))
    rs = float(record.get('root_shell', 0))

    if rs > 0:         return ATTACK_TYPES['root_shell']
    if se > 0.5:       return ATTACK_TYPES['high_serror']
    if re > 0.5:       return ATTACK_TYPES['high_rerror']
    if sb > 100_000:   return ATTACK_TYPES['high_src']
    return ATTACK_TYPES['generic']


def model_info() -> dict:
    _load()
    return {
        'type':     type(_model).__name__,
        'features': len(_feature_cols),
        'classes':  list(_model.classes_),
    }
