"""
Flask API + Dashboard for Network Intrusion Detection System
Run: python src/app.py
"""

import os
import time
import random
import threading
from flask import Flask, render_template, jsonify, request

app = Flask(__name__, template_folder='../templates', static_folder='../static')

# ── Try to import real model; fall back to demo mode ─────────────────────────
try:
    from predict import predict, predict_batch, model_info
    DEMO_MODE = False
    print("[✓] Model loaded — running in LIVE mode")
except Exception as e:
    print(f"[!] Model not found ({e}) — running in DEMO mode")
    DEMO_MODE = True


# ── In-memory event log ───────────────────────────────────────────────────────
MAX_LOG = 200
event_log: list[dict] = []
log_lock  = threading.Lock()
stats = {
    'total': 0, 'attacks': 0, 'normal': 0,
    'dos': 0, 'probe': 0, 'r2l': 0, 'u2r': 0,
}


def _demo_record() -> dict:
    """Generate a random synthetic traffic record for demo mode."""
    return {
        'duration':           random.randint(0, 60),
        'protocol_type':      random.choice(['tcp', 'udp', 'icmp']),
        'service':            random.choice(['http', 'ftp', 'smtp', 'ssh', 'dns', 'private']),
        'flag':               random.choice(['SF', 'S0', 'REJ', 'RSTO', 'SH']),
        'src_bytes':          random.randint(0, 500000),
        'dst_bytes':          random.randint(0, 100000),
        'land':               random.randint(0, 1),
        'wrong_fragment':     random.randint(0, 3),
        'urgent':             random.randint(0, 1),
        'hot':                random.randint(0, 20),
        'num_failed_logins':  random.randint(0, 5),
        'logged_in':          random.randint(0, 1),
        'num_compromised':    random.randint(0, 5),
        'root_shell':         random.randint(0, 1),
        'su_attempted':       random.randint(0, 1),
        'num_root':           random.randint(0, 5),
        'num_file_creations': random.randint(0, 5),
        'num_shells':         random.randint(0, 2),
        'num_access_files':   random.randint(0, 5),
        'num_outbound_cmds':  0,
        'is_host_login':      0,
        'is_guest_login':     random.randint(0, 1),
        'count':              random.randint(1, 512),
        'srv_count':          random.randint(1, 512),
        'serror_rate':        round(random.uniform(0, 1), 2),
        'srv_serror_rate':    round(random.uniform(0, 1), 2),
        'rerror_rate':        round(random.uniform(0, 1), 2),
        'srv_rerror_rate':    round(random.uniform(0, 1), 2),
        'same_srv_rate':      round(random.uniform(0, 1), 2),
        'diff_srv_rate':      round(random.uniform(0, 1), 2),
        'srv_diff_host_rate': round(random.uniform(0, 1), 2),
        'dst_host_count':     random.randint(1, 256),
        'dst_host_srv_count': random.randint(1, 256),
        'dst_host_same_srv_rate':       round(random.uniform(0, 1), 2),
        'dst_host_diff_srv_rate':       round(random.uniform(0, 1), 2),
        'dst_host_same_src_port_rate':  round(random.uniform(0, 1), 2),
        'dst_host_srv_diff_host_rate':  round(random.uniform(0, 1), 2),
        'dst_host_serror_rate':         round(random.uniform(0, 1), 2),
        'dst_host_srv_serror_rate':     round(random.uniform(0, 1), 2),
        'dst_host_rerror_rate':         round(random.uniform(0, 1), 2),
        'dst_host_srv_rerror_rate':     round(random.uniform(0, 1), 2),
    }


def _demo_predict(record: dict) -> dict:
    """Simulate prediction in demo mode."""
    is_attack = random.random() < 0.30   # 30% attack rate for demo
    attack_types = ['DoS / SYN Flood', 'Probe / Port Scan',
                    'Data Exfiltration (R2L)', 'Privilege Escalation (U2R)']
    return {
        'label':       'Intrusion Detected' if is_attack else 'Normal',
        'is_attack':   is_attack,
        'confidence':  round(random.uniform(75, 99), 2),
        'attack_type': random.choice(attack_types) if is_attack else 'N/A',
        'color':       '#ef4444' if is_attack else '#22c55e',
    }


def _log_event(record: dict, result: dict):
    """Append event to in-memory log and update stats."""
    global stats
    event = {
        'ts':          time.strftime('%H:%M:%S'),
        'src':         f"192.168.{random.randint(1,254)}.{random.randint(1,254)}",
        'dst':         f"10.0.{random.randint(0,5)}.{random.randint(1,254)}",
        'protocol':    record.get('protocol_type', 'tcp'),
        'service':     record.get('service', '-'),
        'label':       result['label'],
        'is_attack':   result['is_attack'],
        'confidence':  result['confidence'],
        'attack_type': result['attack_type'],
    }
    with log_lock:
        event_log.append(event)
        if len(event_log) > MAX_LOG:
            event_log.pop(0)
        stats['total']   += 1
        stats['normal']  += 0 if result['is_attack'] else 1
        stats['attacks'] += 1 if result['is_attack'] else 0
        at = result.get('attack_type', '')
        if 'DoS'   in at: stats['dos']   += 1
        if 'Probe' in at: stats['probe'] += 1
        if 'R2L'   in at: stats['r2l']   += 1
        if 'U2R'   in at: stats['u2r']   += 1


# ── Routes ────────────────────────────────────────────────────────────────────
@app.route('/')
def index():
    return render_template('index.html', demo_mode=DEMO_MODE)


@app.route('/api/predict', methods=['POST'])
def api_predict():
    """Predict on a single traffic record."""
    record = request.get_json(force=True)
    result = _demo_predict(record) if DEMO_MODE else predict(record)
    _log_event(record, result)
    return jsonify(result)


@app.route('/api/simulate', methods=['POST'])
def api_simulate():
    """Generate + classify one random traffic packet (for live demo)."""
    record = _demo_record()
    result = _demo_predict(record) if DEMO_MODE else predict(record)
    _log_event(record, result)
    return jsonify({'record': record, 'result': result})


@app.route('/api/events')
def api_events():
    """Return recent event log."""
    n = int(request.args.get('n', 50))
    with log_lock:
        return jsonify(list(reversed(event_log[-n:])))


@app.route('/api/stats')
def api_stats():
    with log_lock:
        return jsonify(dict(stats))


@app.route('/api/model-info')
def api_model_info():
    if DEMO_MODE:
        return jsonify({'type': 'RandomForestClassifier (demo)', 'features': 41, 'classes': [0, 1]})
    return jsonify(model_info())


@app.route('/api/health')
def health():
    return jsonify({'status': 'ok', 'demo_mode': DEMO_MODE})


if __name__ == '__main__':
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)
