import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import silhouette_score

# 1. Load & Preprocessing (Otomatis rapi)
df_raw = pd.read_csv("Social Media Engagement Dataset.csv")
features = ['likes_count', 'shares_count', 'comments_count', 'engagement_rate']
X = df_raw[features].dropna()

scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 2. Hitung Elbow (Inertia) & Silhouette Score
inertia = []
sil_scores = []
k_range = range(2, 11) # Mulai dari 2 karena Silhouette butuh min 2 cluster

for k in k_range:
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)
    sil_scores.append(silhouette_score(X_scaled, kmeans.labels_))

# 3. Visualisasi Grafik Elbow
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(k_range, inertia, marker='o', color='b')
plt.title('Metode Elbow (Inertia)')
plt.xlabel('Jumlah Cluster (K)')
plt.ylabel('Inertia')
plt.grid(True)

# 4. Visualisasi Grafik Silhouette
plt.subplot(1, 2, 2)
plt.plot(k_range, sil_scores, marker='o', color='r')
plt.title('Silhouette Score')
plt.xlabel('Jumlah Cluster (K)')
plt.ylabel('Score (Makin Tinggi Makin Bagus)')
plt.grid(True)

plt.tight_layout()
plt.savefig('analisis_optimal_k.png') # Simpan buat laporan!
plt.show()