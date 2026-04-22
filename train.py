import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import matplotlib.pyplot as plt
import pickle, os, json

print("🛡️ Intrusion Detection (K-Means)")


df = pd.read_csv("intrusion_data.csv")

features = ['duration','src_bytes','dst_bytes','num_connections',
            'failed_logins','num_file_ops','service_port','packet_rate']

X = StandardScaler().fit_transform(df[features])


K = range(2, 9)
scores = [silhouette_score(X, KMeans(k, n_init=10, random_state=42).fit(X).labels_) for k in K]
best_k = K[np.argmax(scores)]
print("Best K:", best_k)


model = KMeans(best_k, n_init=10, random_state=42)
df['cluster'] = model.fit_predict(X)


pca = PCA(2)
df[['pca1','pca2']] = pca.fit_transform(X)


cluster_names = {
    c: df[df.cluster == c]['label'].mode()[0]
    for c in df.cluster.unique()
}


os.makedirs("static", exist_ok=True)


fig, ax = plt.subplots(1,2, figsize=(10,4))

ax[0].plot(list(K), [KMeans(k).fit(X).inertia_ for k in K], 'o-')
ax[0].set_title("Elbow")

ax[1].plot(list(K), scores, 'o-')
ax[1].set_title("Silhouette")

plt.tight_layout()
plt.savefig("static/metrics.png")
plt.close()


plt.figure(figsize=(7,5))
for c in df.cluster.unique():
    sub = df[df.cluster == c]
    plt.scatter(sub.pca1, sub.pca2, label=f"C{c} {cluster_names[c]}", s=20)

plt.legend()
plt.savefig("static/clusters.png")
plt.close()


pickle.dump(model, open("model.pkl","wb"))
pickle.dump(StandardScaler().fit(df[features]), open("scaler.pkl","wb"))
json.dump({str(k):v for k,v in cluster_names.items()}, open("cluster_names.json","w"))

print("Done ✅")