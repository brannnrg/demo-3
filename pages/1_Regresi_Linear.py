import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error

st.set_page_config(
    page_title="Regresi Linear | Prediksi Harga Rumah",
    page_icon="🏠",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #1e3a8a 0%, #3b82f6 100%);
        padding: 24px 28px;
        border-radius: 12px;
        color: white;
        margin-bottom: 25px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.1);
    }
    .main-header h1 {
        color: white !important;
        margin: 0;
        font-size: 28px;
        font-weight: 700;
    }
    .main-header p {
        color: #e0e7ff !important;
        margin: 6px 0 0 0;
        font-size: 15px;
    }
    .metric-card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 18px;
        text-align: center;
        box-shadow: 0 2px 4px rgba(0,0,0,0.02);
    }
    .metric-card h3 {
        margin: 0;
        font-size: 26px;
        color: #1e3a8a;
    }
    .metric-card p {
        margin: 4px 0 0 0;
        color: #64748b;
        font-size: 13px;
        font-weight: 600;
    }
    .pred-box {
        background: linear-gradient(135deg, #059669 0%, #10b981 100%);
        padding: 26px;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 8px 20px rgba(16, 185, 129, 0.25);
        margin: 20px 0;
    }
    .pred-box h2 {
        color: white !important;
        margin: 0;
        font-size: 34px;
        font-weight: 800;
    }
    .pred-box p {
        color: #d1fae5 !important;
        margin: 6px 0 0 0;
        font-size: 16px;
    }
    .waiting-box {
        background-color: #f8fafc;
        border: 2px dashed #cbd5e1;
        border-radius: 12px;
        padding: 28px;
        text-align: center;
        color: #64748b;
        margin: 20px 0;
    }
    .waiting-box h4 {
        color: #334155 !important;
        margin-bottom: 6px;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def load_and_train():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    file_path = os.path.join(base_dir, "data", "DatasetHargaRumah.csv")
    df = pd.read_csv(file_path)

    feature_cols = ['luas_rumah', 'jumlah_kamar', 'jumlah_kamar_mandi', 'usia_rumah', 'jarak_pusat_kota']
    target_col = 'harga_juta'

    X = df[feature_cols]
    y = df[target_col]

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42)

    model = LinearRegression()
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))

    n = X_test.shape[0]
    p = X_test.shape[1]
    adj_r2 = 1 - (1 - r2) * (n - 1) / (n - p - 1)

    return {
        'df': df,
        'model': model,
        'feature_cols': feature_cols,
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train,
        'y_test': y_test,
        'y_pred': y_pred,
        'metrics': {
            'r2': r2,
            'adj_r2': adj_r2,
            'mae': mae,
            'rmse': rmse,
        },
    }


data_pack = load_and_train()
df = data_pack['df']
model = data_pack['model']
metrics = data_pack['metrics']

with st.sidebar:
    st.title("Regresi Linear")
    st.markdown("**Dataset: Estimasi Harga Rumah**")
    menu = st.radio(
        "Pilih Sub-Menu:",
        ["Kalkulator Prediksi", "Metrik & Evaluasi Model", "Eksplorasi Data & Korelasi"],
        index=0,
    )
    st.markdown("---")
    st.info("Atur slider spesifikasi properti, kemudian tekan tombol **Hitung Estimasi Harga Rumah** untuk memproses perhitungan.")

st.markdown("""
<div class="main-header">
    <h1>Prediksi Harga Rumah (Multiple Linear Regression)</h1>
    <p>Implementasi Machine Learning untuk estimasi nilai pasar properti berbasis regresi linear berganda</p>
</div>
""", unsafe_allow_html=True)

if menu == "Kalkulator Prediksi":
    st.subheader("Simulasi & Estimasi Harga Rumah")
    st.write("Pilih preset cepat atau sesuaikan parameter di bawah, lalu klik tombol **Hitung Estimasi Harga Rumah**.")

    if 'preset_luas' not in st.session_state:
        st.session_state.preset_luas = 115.0
        st.session_state.preset_kamar = 3
        st.session_state.preset_km = 2
        st.session_state.preset_usia = 8.0
        st.session_state.preset_jarak = 10.0

    st.markdown("**Pilihan Preset Spesifikasi (Opsional):**")
    col_p1, col_p2, col_p3, col_p4 = st.columns(4)
    if col_p1.button("Rumah Tipe 45 (Subsidi)", use_container_width=True):
        st.session_state.preset_luas = 45.0
        st.session_state.preset_kamar = 2
        st.session_state.preset_km = 1
        st.session_state.preset_usia = 2.0
        st.session_state.preset_jarak = 15.0
        st.rerun()
    if col_p2.button("Rumah Tipe 70 (Menengah)", use_container_width=True):
        st.session_state.preset_luas = 70.0
        st.session_state.preset_kamar = 3
        st.session_state.preset_km = 2
        st.session_state.preset_usia = 5.0
        st.session_state.preset_jarak = 10.0
        st.rerun()
    if col_p3.button("Rumah Tipe 120 (Keluarga)", use_container_width=True):
        st.session_state.preset_luas = 120.0
        st.session_state.preset_kamar = 4
        st.session_state.preset_km = 2
        st.session_state.preset_usia = 3.0
        st.session_state.preset_jarak = 6.0
        st.rerun()
    if col_p4.button("Rumah Tipe 200+ (Mewah)", use_container_width=True):
        st.session_state.preset_luas = 220.0
        st.session_state.preset_kamar = 5
        st.session_state.preset_km = 4
        st.session_state.preset_usia = 1.0
        st.session_state.preset_jarak = 3.5
        st.rerun()

    st.markdown("---")

    with st.form("form_estimasi_harga"):
        col1, col2 = st.columns(2)
        with col1:
            st.markdown("#### Parameter Fisik Properti")
            luas = st.slider("Luas Rumah (m²)", min_value=30.0, max_value=300.0, value=float(st.session_state.preset_luas), step=1.0)
            kamar = st.slider("Jumlah Kamar Tidur", min_value=1, max_value=8, value=int(st.session_state.preset_kamar), step=1)
            kamar_mandi = st.slider("Jumlah Kamar Mandi", min_value=1, max_value=5, value=int(st.session_state.preset_km), step=1)
        with col2:
            st.markdown("#### Parameter Lokasi & Bangunan")
            usia = st.slider("Usia Bangunan (Tahun)", min_value=0.0, max_value=35.0, value=float(st.session_state.preset_usia), step=0.5)
            jarak = st.slider("Jarak ke Pusat Kota (Km)", min_value=0.5, max_value=25.0, value=float(st.session_state.preset_jarak), step=0.5)

        submit_btn = st.form_submit_button("Hitung Estimasi Harga Rumah", type="primary", use_container_width=True)

    if submit_btn:
        input_df = pd.DataFrame([{
            'luas_rumah': luas,
            'jumlah_kamar': kamar,
            'jumlah_kamar_mandi': kamar_mandi,
            'usia_rumah': usia,
            'jarak_pusat_kota': jarak,
        }])
        pred_juta = model.predict(input_df)[0]
        pred_rupiah = pred_juta * 1_000_000
        st.session_state.hasil_prediksi = {
            'pred_juta': pred_juta,
            'pred_rupiah': pred_rupiah,
            'luas': luas,
            'kamar': kamar,
            'kamar_mandi': kamar_mandi,
            'usia': usia,
            'jarak': jarak,
        }

    if 'hasil_prediksi' in st.session_state:
        p = st.session_state.hasil_prediksi
        st.markdown(f"""
        <div class="pred-box">
            <p>HASIL ESTIMASI HARGA PASAR</p>
            <h2>Rp {p['pred_rupiah']:,.0f}</h2>
            <p>Setara dengan: <b>{p['pred_juta']:,.2f} Juta Rupiah</b></p>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("#### Rincian Kontribusi Fitur terhadap Harga")
        coefs = model.coef_
        intercept = model.intercept_

        kontribusi = [
            {"Fitur": "Nilai Dasar (Intersep)", "Nilai Input": "-", "Bobot Koefisien": f"{intercept:+.2f}", "Pengaruh (Juta Rp)": f"{intercept:+.2f}"},
            {"Fitur": "Luas Rumah", "Nilai Input": f"{p['luas']} m²", "Bobot Koefisien": f"{coefs[0]:+.2f}", "Pengaruh (Juta Rp)": f"{p['luas'] * coefs[0]:+.2f}"},
            {"Fitur": "Jumlah Kamar Tidur", "Nilai Input": f"{p['kamar']} unit", "Bobot Koefisien": f"{coefs[1]:+.2f}", "Pengaruh (Juta Rp)": f"{p['kamar'] * coefs[1]:+.2f}"},
            {"Fitur": "Jumlah Kamar Mandi", "Nilai Input": f"{p['kamar_mandi']} unit", "Bobot Koefisien": f"{coefs[2]:+.2f}", "Pengaruh (Juta Rp)": f"{p['kamar_mandi'] * coefs[2]:+.2f}"},
            {"Fitur": "Usia Bangunan", "Nilai Input": f"{p['usia']} th", "Bobot Koefisien": f"{coefs[3]:+.2f}", "Pengaruh (Juta Rp)": f"{p['usia'] * coefs[3]:+.2f}"},
            {"Fitur": "Jarak Pusat Kota", "Nilai Input": f"{p['jarak']} km", "Bobot Koefisien": f"{coefs[4]:+.2f}", "Pengaruh (Juta Rp)": f"{p['jarak'] * coefs[4]:+.2f}"},
        ]
        st.table(pd.DataFrame(kontribusi))
    else:
        st.markdown("""
        <div class="waiting-box">
            <h4>Menunggu Input</h4>
            <p>Ubah nilai slider sesuai spesifikasi rumah yang diinginkan, kemudian tekan tombol <b>Hitung Estimasi Harga Rumah</b> di atas.</p>
        </div>
        """, unsafe_allow_html=True)

elif menu == "Metrik & Evaluasi Model":
    st.subheader("Performa & Evaluasi Model Regresi Linear")
    st.write("Model dilatih menggunakan 80% data latih dan dievaluasi terhadap 20% data uji (*Hold-Out Validation*, `random_state=42`).")

    c1, c2, c3, c4 = st.columns(4)
    c1.markdown(f"""<div class="metric-card"><h3>{metrics['r2']*100:.2f}%</h3><p>R² SCORE</p></div>""", unsafe_allow_html=True)
    c2.markdown(f"""<div class="metric-card"><h3>{metrics['adj_r2']*100:.2f}%</h3><p>ADJUSTED R²</p></div>""", unsafe_allow_html=True)
    c3.markdown(f"""<div class="metric-card"><h3>Rp {metrics['mae']:.2f} Jt</h3><p>MAE</p></div>""", unsafe_allow_html=True)
    c4.markdown(f"""<div class="metric-card"><h3>Rp {metrics['rmse']:.2f} Jt</h3><p>RMSE</p></div>""", unsafe_allow_html=True)

    st.markdown("---")
    coefs = model.coef_
    intercept = model.intercept_

    st.markdown("#### Persamaan Matematis Model Regresi:")
    st.latex(
        rf"\text{{Harga (Juta)}} = {intercept:.2f}"
        rf" {coefs[0]:+.2f}(\text{{Luas}})"
        rf" {coefs[1]:+.2f}(\text{{Kamar}})"
        rf" {coefs[2]:+.2f}(\text{{K.Mandi}})"
        rf" {coefs[3]:+.2f}(\text{{Usia}})"
        rf" {coefs[4]:+.2f}(\text{{Jarak}})"
    )

    st.markdown(f"""
    **Interpretasi Koefisien:**
    * **Luas Rumah ({coefs[0]:+.2f} Juta/m²):** Setiap penambahan 1 m² luas bangunan mengubah estimasi harga sebesar Rp {coefs[0]:.2f} Juta.
    * **Jumlah Kamar ({coefs[1]:+.2f} Juta/kamar):** Tiap tambahan 1 kamar tidur berkontribusi sebesar Rp {coefs[1]:.2f} Juta.
    * **Kamar Mandi ({coefs[2]:+.2f} Juta/unit):** Tambahan 1 kamar mandi berkontribusi sebesar Rp {coefs[2]:.2f} Juta.
    * **Usia Rumah ({coefs[3]:+.2f} Juta/tahun):** Bangunan mengalami perubahan nilai sebesar Rp {coefs[3]:.2f} Juta per tahun.
    * **Jarak ke Kota ({coefs[4]:+.2f} Juta/km):** Semakin jauh 1 km dari pusat kota, harga rumah berubah sebesar Rp {coefs[4]:.2f} Juta.
    """)

    st.markdown("---")
    st.markdown("#### Scatter Plot: Harga Aktual vs Harga Prediksi")

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.scatter(data_pack['y_test'], data_pack['y_pred'], color='#2563eb', alpha=0.75, edgecolors='k', s=55, label='Sampel Data Uji')
    min_v = min(data_pack['y_test'].min(), data_pack['y_pred'].min())
    max_v = max(data_pack['y_test'].max(), data_pack['y_pred'].max())
    ax.plot([min_v, max_v], [min_v, max_v], 'r--', lw=2, label='Garis Ideal Prediksi Sempurna (y = x)')
    ax.set_xlabel('Harga Rumah Aktual (Juta Rp)', fontsize=11)
    ax.set_ylabel('Harga Rumah Prediksi (Juta Rp)', fontsize=11)
    ax.set_title(f"Perbandingan Nilai Aktual vs Prediksi Model (R² = {metrics['r2']*100:.2f}%)", fontsize=12, fontweight='bold')
    ax.legend()
    ax.grid(True, linestyle=':', alpha=0.6)
    st.pyplot(fig)
    plt.close(fig)

else:
    st.subheader("Eksplorasi Dataset & Matriks Korelasi")
    st.write(f"Total Sampel Dataset: **{df.shape[0]} baris data properti**.")

    st.markdown("#### Cuplikan Data Properti:")
    st.dataframe(df.head(15), use_container_width=True)

    st.markdown("---")
    col_h1, col_h2 = st.columns(2)

    with col_h1:
        st.markdown("#### Matriks Korelasi Fitur")
        corr = df.corr()
        fig_corr, ax_corr = plt.subplots(figsize=(6, 5))
        sns.heatmap(corr, annot=True, fmt=".2f", cmap='Blues', cbar=True, ax=ax_corr, square=True)
        ax_corr.set_title("Korelasi Antar Fitur & Target", fontsize=11, fontweight='bold')
        st.pyplot(fig_corr)
        plt.close(fig_corr)

    with col_h2:
        st.markdown("#### Statistik Deskriptif Dataset")
        st.dataframe(
            df.describe().T[['mean', 'std', 'min', '50%', 'max']].rename(columns={'50%': 'median'}),
            use_container_width=True,
        )
