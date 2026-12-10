import streamlit as st
import os

st.set_page_config(
    page_title="Portal Machine Learning | Regresi, KNN & Naive Bayes",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #2563eb 100%);
        padding: 32px 36px;
        border-radius: 16px;
        color: white;
        margin-bottom: 28px;
        box-shadow: 0 10px 25px rgba(30, 58, 138, 0.22);
    }
    .hero-banner h1 {
        color: white !important;
        margin: 0;
        font-size: 30px;
        font-weight: 800;
        letter-spacing: -0.3px;
    }
    .hero-banner p {
        color: #dbeafe !important;
        margin: 10px 0 0 0;
        font-size: 15px;
        line-height: 1.6;
    }
    .module-card {
        background-color: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 22px;
        height: 100%;
        box-shadow: 0 4px 12px rgba(15, 23, 42, 0.04);
    }
    .module-badge {
        display: inline-block;
        padding: 4px 10px;
        border-radius: 999px;
        font-size: 12px;
        font-weight: 700;
        margin-bottom: 10px;
    }
    .badge-reg { background-color: #dbeafe; color: #1e40af; }
    .badge-knn { background-color: #dcfce7; color: #166534; }
    .badge-nb  { background-color: #fef3c7; color: #92400e; }
    .module-card h3 {
        margin: 0 0 8px 0;
        color: #0f172a;
        font-size: 20px;
    }
    .module-card p {
        color: #475569;
        font-size: 14px;
        line-height: 1.55;
        margin-bottom: 14px;
    }
    .module-meta {
        font-size: 12.5px;
        color: #64748b;
        background: #f8fafc;
        border-radius: 8px;
        padding: 10px 12px;
        border: 1px solid #f1f5f9;
    }
</style>
""", unsafe_allow_html=True)

with st.sidebar:
    st.title("Machine Learning App")
    st.caption("Demo 3 — Deployment Web Terintegrasi")
    st.markdown("---")
    st.markdown("**Identitas:**")
    st.markdown("- Kelompok 2 / Kelas 3C\n- Teknik Informatika\n- Universitas Nusantara PGRI Kediri")
    st.markdown("---")
    st.info("Pilih modul pada menu navigasi di sidebar kiri atau klik tombol di halaman utama.")

st.markdown("""
<div class="hero-banner">
    <h1>Portal Aplikasi Machine Learning</h1>
    <p>
        Deployment web interaktif terintegrasi yang menggabungkan tiga modul pemodelan:
        <b>Regresi Linear Berganda</b>, <b>Klasifikasi K-Nearest Neighbors (KNN)</b>, dan
        <b>Klasifikasi Naive Bayes (GaussianNB &amp; CategoricalNB)</b>.
    </p>
</div>
""", unsafe_allow_html=True)

st.subheader("Pilih Modul Pemodelan")

col1, col2, col3 = st.columns(3)

with col1:
    st.markdown("""
    <div class="module-card">
        <span class="module-badge badge-reg">REGRESI</span>
        <h3>Multiple Linear Regression</h3>
        <p>Estimasi harga rumah berdasarkan luas bangunan, jumlah kamar, kamar mandi, usia bangunan, dan jarak ke pusat kota.</p>
        <div class="module-meta">
            <b>Dataset:</b> DatasetHargaRumah.csv<br>
            <b>Fitur:</b> Kalkulator Prediksi, Kontribusi Fitur, R², MAE, RMSE, Matriks Korelasi.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    st.page_link("pages/1_Regresi_Linear.py", label="Buka Modul Regresi Linear →", use_container_width=True)

with col2:
    st.markdown("""
    <div class="module-card">
        <span class="module-badge badge-knn">KLASIFIKASI</span>
        <h3>K-Nearest Neighbors (KNN)</h3>
        <p>Klasifikasi berbasis jarak Euclidean dengan pemilihan nilai K (1–20), MinMaxScaler, kurva akurasi, dan evaluasi 3 skenario split.</p>
        <div class="module-meta">
            <b>Dataset:</b> balance-scale.csv &amp; iris.csv<br>
            <b>Fitur:</b> Eksplorasi, Confusion Matrix, Kurva K, 3 Skenario (80:20, 70:30, 60:40), Prediksi Baru.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    st.page_link("pages/2_Klasifikasi_KNN.py", label="Buka Modul Klasifikasi KNN →", use_container_width=True)

with col3:
    st.markdown("""
    <div class="module-card">
        <span class="module-badge badge-nb">KLASIFIKASI</span>
        <h3>Naive Bayes Classifier</h3>
        <p>Klasifikasi probabilistik menggunakan <b>GaussianNB</b> dan <b>CategoricalNB</b> lengkap dengan perbandingan performa antar skenario.</p>
        <div class="module-meta">
            <b>Dataset:</b> balance-scale.csv &amp; iris.csv<br>
            <b>Fitur:</b> Evaluasi Model, Komparasi GaussianNB vs CategoricalNB, Probabilitas &amp; Prediksi Baru.
        </div>
    </div>
    """, unsafe_allow_html=True)
    st.write("")
    st.page_link("pages/3_Klasifikasi_Naive_Bayes.py", label="Buka Modul Naive Bayes →", use_container_width=True)

st.markdown("---")
st.subheader("Ringkasan Dataset Tersedia")

data_dir = os.path.join(os.path.dirname(__file__), "data")
c_info1, c_info2, c_info3 = st.columns(3)
c_info1.metric("DatasetHargaRumah.csv", "Tersedia" if os.path.exists(os.path.join(data_dir, "DatasetHargaRumah.csv")) else "Tidak Ditemukan", "Modul Regresi")
c_info2.metric("balance-scale.csv", "Tersedia" if os.path.exists(os.path.join(data_dir, "balance-scale.csv")) else "Tidak Ditemukan", "Modul KNN & Naive Bayes")
c_info3.metric("iris.csv", "Tersedia" if os.path.exists(os.path.join(data_dir, "iris.csv")) else "Tidak Ditemukan", "Modul KNN & Naive Bayes")
