import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# 1. Load Data
df = pd.read_csv("Social Media Engagement Dataset.csv")
features = ['likes_count', 'shares_count', 'comments_count', 'engagement_rate']
X = df[features].dropna()

# 2. Scaling (Sesuai Modul)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3. Hitung Inertia untuk Elbow Method
inertia = []
k_range = range(1, 11)
for k in k_range:
    kmeans = KMeans(n_clusters=k, random_state=42)
    kmeans.fit(X_scaled)
    inertia.append(kmeans.inertia_)

# 4. Visualisasi (Simpan untuk Laporan)
plt.figure(figsize=(8, 5))
plt.plot(k_range, inertia, marker='o', color='b')
plt.title('Metode Elbow untuk Menentukan K Optimal')
plt.xlabel('Jumlah Cluster (K)')
plt.ylabel('Inertia')
plt.grid(True)
plt.savefig('grafik_elbow.png') # Gambar ini buat di Laporan
plt.show()