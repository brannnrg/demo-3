import os
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB, CategoricalNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #92400e 0%, #d97706 100%);
        padding: 22px 26px;
        border-radius: 12px;
        color: white;
        margin-bottom: 22px;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
    }
    .main-header h1 {
        color: white !important;
        margin: 0;
        font-size: 26px;
        font-weight: 700;
    }
    .main-header p {
        color: #fef3c7 !important;
        margin: 5px 0 0 0;
        font-size: 14px;
    }
    .card {
        background-color: #f8fafc;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 16px;
        margin-bottom: 16px;
    }
    .metric-value {
        font-size: 28px;
        font-weight: 700;
        color: #92400e;
    }
</style>
""", unsafe_allow_html=True)

st.markdown("""
<div class="main-header">
    <h1>Klasifikasi Naive Bayes (GaussianNB &amp; CategoricalNB)</h1>
    <p>Evaluasi algoritma Naive Bayes pada dataset Balance Scale dan Iris dengan 3 skenario split</p>
</div>
""", unsafe_allow_html=True)


@st.cache_data
def load_datasets():
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    data_dir = os.path.join(base_dir, "data")
    df_iris = pd.read_csv(os.path.join(data_dir, "iris.csv"))
    df_bal = pd.read_csv(os.path.join(data_dir, "balance-scale.csv"))
    return df_iris, df_bal


def build_nb_model(variant_name: str):
    if variant_name == "GaussianNB":
        return GaussianNB()
    return CategoricalNB()


df_iris, df_bal = load_datasets()

with st.sidebar:
    st.header("Pengaturan Model Naive Bayes")
    dataset_choice = st.selectbox(
        "Pilih Dataset:",
        ["Balance Scale Dataset", "Iris Dataset"],
    )

    nb_variant = st.radio(
        "Pilih Varian Naive Bayes:",
        ["GaussianNB", "CategoricalNB"],
        index=0,
    )

    st.markdown("---")
    st.subheader("Parameter Pembagian Data")
    split_mode = st.radio(
        "Rasio Data Latih : Uji",
        ["80% : 20% (Skenario 1)", "70% : 30% (Skenario 2)", "60% : 40% (Skenario 3)"],
    )

    if split_mode == "80% : 20% (Skenario 1)":
        test_size = 0.20
    elif split_mode == "70% : 30% (Skenario 2)":
        test_size = 0.30
    else:
        test_size = 0.40

    st.markdown("---")
    st.info("Split konsisten dengan notebook Kelompok 2 (`random_state=3`).")

if dataset_choice == "Balance Scale Dataset":
    df_active = df_bal
    target_col = "Class"
    feature_cols = ['L-Weight', 'L-Distance', 'R-Weight', 'R-Distance']
    x = np.array(df_active[feature_cols].values, dtype=np.float64)
    y = np.array(df_active[target_col].tolist())
    class_labels = ['B', 'L', 'R']
else:
    df_active = df_iris
    target_col = "Species"
    feature_cols = ['SepalLengthCm', 'SepalWidthCm', 'PetalLengthCm', 'PetalWidthCm']
    x = np.array(df_active[feature_cols].values, dtype=np.float64)
    y = np.array(df_active[target_col].tolist())
    class_labels = sorted(list(set(y)))

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=test_size, random_state=3
)

nb_model = build_nb_model(nb_variant).fit(x_train, y_train)
y_pred = nb_model.predict(x_test)
akurasi_aktif = accuracy_score(y_test, y_pred)

tab1, tab2, tab3 = st.tabs([
    "Eksplorasi Data",
    "Evaluasi Model Aktif",
    "Klasifikasi Data Baru",
])

with tab1:
    st.subheader(f"Dataset Aktif: {dataset_choice}")

    col_d1, col_d2, col_d3 = st.columns(3)
    col_d1.metric("Total Sampel", f"{df_active.shape[0]} baris")
    col_d2.metric("Jumlah Fitur", f"{len(feature_cols)} atribut")
    col_d3.metric("Data Latih / Uji", f"{len(x_train)} / {len(x_test)}")

    st.markdown("#### Preview Data")
    st.dataframe(df_active.head(10), use_container_width=True)

    col_info1, col_info2 = st.columns(2)
    with col_info1:
        st.markdown(f"#### Sebaran Kelas Target (`{target_col}`)")
        vc = df_active[target_col].value_counts().reset_index()
        vc.columns = [target_col, "Jumlah"]
        st.dataframe(vc, use_container_width=True)
    with col_info2:
        st.markdown("#### Statistik Deskriptif")
        st.dataframe(df_active[feature_cols].describe(), use_container_width=True)

with tab2:
    st.subheader(f"Hasil Evaluasi {nb_variant}")

    col_m1, col_m2, col_m3 = st.columns(3)
    col_m1.markdown(
        f'<div class="card"><p style="margin:0;color:#64748b;">Akurasi Model Aktif</p>'
        f'<div class="metric-value">{akurasi_aktif*100:.2f}%</div>'
        f'<p style="margin:0;font-size:12px;color:#059669;">{nb_variant} | Split {int((1-test_size)*100)}:{int(test_size*100)}</p></div>',
        unsafe_allow_html=True,
    )
    col_m2.markdown(
        f'<div class="card"><p style="margin:0;color:#64748b;">Jumlah Data Uji</p>'
        f'<div class="metric-value">{len(x_test)}</div>'
        f'<p style="margin:0;font-size:12px;color:#64748b;">dari {len(x)} total sampel</p></div>',
        unsafe_allow_html=True,
    )
    col_m3.markdown(
        f'<div class="card"><p style="margin:0;color:#64748b;">Jumlah Prediksi Benar</p>'
        f'<div class="metric-value">{int((y_pred == y_test).sum())} / {len(y_test)}</div>'
        f'<p style="margin:0;font-size:12px;color:#64748b;">random_state = 3</p></div>',
        unsafe_allow_html=True,
    )

    col_eval1, col_eval2 = st.columns(2)
    with col_eval1:
        st.markdown("#### Confusion Matrix")
        fig_cm, ax_cm = plt.subplots(figsize=(5, 4))
        cm = confusion_matrix(y_test, y_pred, labels=class_labels)
        sns.heatmap(cm, annot=True, fmt='d', cmap='YlOrBr', ax=ax_cm, xticklabels=class_labels, yticklabels=class_labels)
        ax_cm.set_xlabel("Prediksi")
        ax_cm.set_ylabel("Aktual")
        st.pyplot(fig_cm)
        plt.close(fig_cm)

    with col_eval2:
        st.markdown("#### Classification Report")
        rep = classification_report(y_test, y_pred, output_dict=True, zero_division=0)
        st.dataframe(pd.DataFrame(rep).transpose(), use_container_width=True)

with tab3:
    st.subheader("Klasifikasi Data Baru")
    st.write(f"Masukkan nilai fitur untuk memprediksi kelas menggunakan **{nb_variant}** pada **{dataset_choice}**:")

    cols_in = st.columns(len(feature_cols))
    input_values = []

    for idx_f, f_name in enumerate(feature_cols):
        with cols_in[idx_f]:
            if dataset_choice == "Balance Scale Dataset":
                default_vals = [4, 3, 2, 1]
                val = st.number_input(f_name, min_value=1, max_value=5, value=default_vals[idx_f], step=1, key=f"nb_bal_{f_name}")
            else:
                default_vals = [5.1, 3.5, 1.4, 0.2]
                val = st.number_input(f_name, min_value=0.1, max_value=10.0, value=default_vals[idx_f], step=0.1, key=f"nb_iris_{f_name}")
            input_values.append(val)

    if st.button("Prediksi Data Baru (Naive Bayes)", type="primary", use_container_width=True):
        input_arr = np.array([input_values], dtype=np.float64)
        try:
            pred_new = nb_model.predict(input_arr)[0]
            proba_new = nb_model.predict_proba(input_arr)[0]

            st.success(f"### Hasil Prediksi Kelas ({nb_variant}): **{pred_new}**")
            if dataset_choice == "Balance Scale Dataset":
                ket = "Seimbang (Balanced)" if pred_new == 'B' else ("Condong ke Kiri (Left)" if pred_new == 'L' else "Condong ke Kanan (Right)")
                st.info(f"Keterangan Fisik: **{ket}**")

            st.markdown("#### Probabilitas Posterior per Kelas")
            df_proba = pd.DataFrame({
                "Kelas": nb_model.classes_,
                "Probabilitas (%)": [f"{p*100:.2f}%" for p in proba_new],
            })
            st.table(df_proba)

        except IndexError:
            st.warning(
                "Nilai input berada di luar rentang kategori data latih untuk CategoricalNB. "
                "Gunakan **GaussianNB** untuk fitur numerik kontinu atau sesuaikan nilai input."
            )
