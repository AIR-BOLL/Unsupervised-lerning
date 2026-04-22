from flask import Flask, render_template, request, jsonify
import pickle
import json
import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)


with open('model.pkl', 'rb') as f:
    model = pickle.load(f)
with open('scaler.pkl', 'rb') as f:
    scaler = pickle.load(f)
with open('cluster_names.json', 'r') as f:
    cluster_names = json.load(f)

df_full = pd.read_csv('intrusion_data.csv')

FEATURES = ['duration', 'src_bytes', 'dst_bytes',
            'num_connections', 'failed_logins',
            'num_file_ops', 'service_port', 'packet_rate']

THREAT_META = {
    'normal':            {'color': '#10B981', 'icon': '✅', 'risk': 'Low',    'badge': 'success'},
    'ddos':              {'color': '#EF4444', 'icon': '💥', 'risk': 'Critical','badge': 'danger'},
    'brute_force':       {'color': '#F59E0B', 'icon': '🔓', 'risk': 'High',   'badge': 'warning'},
    'data_exfiltration': {'color': '#8B5CF6', 'icon': '📤', 'risk': 'High',   'badge': 'purple'},
}

def get_stats():
    X = df_full[FEATURES]
    X_sc = scaler.transform(X)
    clusters = model.predict(X_sc)
    counts = {}
    for c, name in cluster_names.items():
        cnt = int((clusters == int(c)).sum())
        counts[name] = counts.get(name, 0) + cnt
    total = len(df_full)
    attacks = total - counts.get('normal', 0)
    return {
        'total': total,
        'attacks': attacks,
        'normal': counts.get('normal', 0),
        'attack_rate': round(attacks / total * 100, 1),
        'cluster_counts': counts
    }

@app.route('/')
def index():
    stats = get_stats()
    return render_template('index.html', stats=stats,
                           threat_meta=THREAT_META,
                           cluster_names=cluster_names)

@app.route('/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        values = [float(data.get(f, 0)) for f in FEATURES]
        X = np.array(values).reshape(1, -1)
        X_sc = scaler.transform(X)
        cluster = int(model.predict(X_sc)[0])
        threat = cluster_names[str(cluster)]
        meta = THREAT_META.get(threat, {'color': '#64748B', 'icon': '❓', 'risk': 'Unknown', 'badge': 'secondary'})


        distances = np.linalg.norm(model.cluster_centers_ - X_sc, axis=1)
        anomaly_score = round(float(distances[cluster]), 3)

        return jsonify({
            'cluster': cluster,
            'threat_type': threat,
            'risk_level': meta['risk'],
            'color': meta['color'],
            'icon': meta['icon'],
            'anomaly_score': anomaly_score,
            'status': 'ok'
        })
    except Exception as e:
        return jsonify({'status': 'error', 'message': str(e)}), 400

@app.route('/api/stats')
def api_stats():
    return jsonify(get_stats())

if __name__ == '__main__':
    print("\n🛡️  Cybersecurity Intrusion Detection System")
    print("   Running at: http://127.0.0.1:5000\n")
    app.run(debug=True)
