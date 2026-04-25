from flask import Flask, render_template, request
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
import os

app = Flask(__name__)

# Konfigurasi folder static
UPLOAD_FOLDER = 'static/plots'
if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)

# --- PROSES OTOMATISASI FORMAT DATASET ---
# Kita siapkan data di tingkat global agar efisien
df_raw = pd.read_csv("Social Media Engagement Dataset.csv")
variabel_pilihan = ['post_id', 'likes_count', 'shares_count', 'comments_count', 'engagement_rate']
# df_clean inilah yang akan kita pakai terus (hanya variabel terpilih)
df_clean = df_raw[variabel_pilihan].dropna().copy()

# Preprocessing: Normalisasi (Wajib sebelum Clustering)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(df_clean[['likes_count', 'shares_count', 'comments_count', 'engagement_rate']])

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/proses', methods=['POST'])
def proses():
    k = int(request.form.get('k_value', 3))
    
    if k < 2:
        return "<h3>Error: Jumlah Cluster (K) minimal harus 2!</h3><a href='/'>Kembali</a>"
    
    # Jalankan K-Means pada data yang sudah di-scale
    kmeans = KMeans(n_clusters=k, init='k-means++', random_state=42)
    clusters = kmeans.fit_predict(X_scaled)
    
    # Masukkan hasil cluster kembali ke dataframe clean
    df_clean['Cluster'] = clusters
    
    # Visualisasi Scatter Plot
    plt.figure(figsize=(10, 6))
    sns.scatterplot(data=df_clean, x='likes_count', y='engagement_rate', 
                    hue='Cluster', palette='viridis', s=100)
    plt.title(f'Hasil Clustering Pengguna (K={k})')
    plt.xlabel('Jumlah Likes')
    plt.ylabel('Engagement Rate')
    
    plot_path = os.path.join(UPLOAD_FOLDER, 'cluster_plot.png')
    plt.savefig(plot_path)
    plt.close()

    # --- BAGIAN YANG KAMU TANYAKAN ---
    # Mengambil 10 sampel data untuk ditampilkan di tabel (mirip format dosen)
    data_tabel = df_clean[['post_id', 'likes_count', 'shares_count', 'comments_count', 'Cluster']].head(10).values.tolist()

    return render_template('result.html', k=k, plot_url=plot_path, data_list=data_tabel)

if __name__ == '__main__':
    # Jangan pakai debug=True saat sudah online
    port = int(os.environ.get("PORT", 5000))
    app.run(host='0.0.0.0', port=port)