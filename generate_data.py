import pandas as pd
import numpy as np

np.random.seed(42)
n = 500


normal = pd.DataFrame({
    'duration':        np.random.exponential(2, 300),
    'src_bytes':       np.random.normal(5000, 1500, 300).clip(0),
    'dst_bytes':       np.random.normal(4500, 1200, 300).clip(0),
    'num_connections': np.random.randint(1, 15, 300),
    'failed_logins':   np.random.randint(0, 2, 300),
    'num_file_ops':    np.random.randint(0, 10, 300),
    'service_port':    np.random.choice([80, 443, 22, 25], 300),
    'packet_rate':     np.random.normal(50, 10, 300).clip(0),
    'label': 'normal'
})


ddos = pd.DataFrame({
    'duration':        np.random.exponential(0.3, 80),
    'src_bytes':       np.random.normal(200, 100, 80).clip(0),
    'dst_bytes':       np.random.normal(100, 50, 80).clip(0),
    'num_connections': np.random.randint(200, 1000, 80),
    'failed_logins':   np.random.randint(0, 3, 80),
    'num_file_ops':    np.random.randint(0, 2, 80),
    'service_port':    np.full(80, 80),
    'packet_rate':     np.random.normal(950, 50, 80).clip(0),
    'label': 'ddos'
})


brute = pd.DataFrame({
    'duration':        np.random.exponential(5, 70),
    'src_bytes':       np.random.normal(800, 200, 70).clip(0),
    'dst_bytes':       np.random.normal(300, 100, 70).clip(0),
    'num_connections': np.random.randint(50, 200, 70),
    'failed_logins':   np.random.randint(10, 50, 70),
    'num_file_ops':    np.random.randint(0, 3, 70),
    'service_port':    np.random.choice([22, 3389], 70),
    'packet_rate':     np.random.normal(120, 30, 70).clip(0),
    'label': 'brute_force'
})


exfil = pd.DataFrame({
    'duration':        np.random.exponential(30, 50),
    'src_bytes':       np.random.normal(500, 150, 50).clip(0),
    'dst_bytes':       np.random.normal(80000, 20000, 50).clip(0),
    'num_connections': np.random.randint(1, 5, 50),
    'failed_logins':   np.random.randint(0, 2, 50),
    'num_file_ops':    np.random.randint(20, 100, 50),
    'service_port':    np.random.choice([443, 21], 50),
    'packet_rate':     np.random.normal(200, 40, 50).clip(0),
    'label': 'data_exfiltration'
})

df = pd.concat([normal, ddos, brute, exfil], ignore_index=True).sample(frac=1, random_state=42)
df.to_csv("intrusion_data.csv", index=False)
print(f"✅ Dataset created: {len(df)} rows")
print(df['label'].value_counts())
