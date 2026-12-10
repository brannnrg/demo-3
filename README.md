# Portal Aplikasi Machine Learning (Demo 3 Deploy)

Aplikasi web interaktif multi-halaman berbasis **Streamlit** yang menggabungkan tiga modul pemodelan Machine Learning:
1. **Regresi Linear Berganda** (`pages/1_Regresi_Linear.py`) — Prediksi Harga Rumah (`data/DatasetHargaRumah.csv`)
2. **Klasifikasi KNN** (`pages/2_Klasifikasi_KNN.py`) — Balance Scale & Iris (`data/balance-scale.csv`, `data/iris.csv`)
3. **Klasifikasi Naive Bayes** (`pages/3_Klasifikasi_Naive_Bayes.py`) — GaussianNB & CategoricalNB pada Balance Scale & Iris

## Struktur Folder
```
demo 3 deploy/
├── app.py
├── requirements.txt
├── jalankan_web.bat
├── .streamlit/
│   └── config.toml
├── data/
│   ├── DatasetHargaRumah.csv
│   ├── balance-scale.csv
│   └── iris.csv
└── pages/
    ├── 1_Regresi_Linear.py
    ├── 2_Klasifikasi_KNN.py
    └── 3_Klasifikasi_Naive_Bayes.py
```

## Menjalankan Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```
Atau klik dua kali `jalankan_web.bat` di Windows.

## Deploy ke Streamlit Community Cloud
1. Upload seluruh isi folder `demo 3 deploy` ke repository GitHub baru.
2. Buka https://share.streamlit.io dan klik **New app**.
3. Pilih repository, branch (`main`), dan set **Main file path** ke `app.py`.
4. Klik **Deploy**.
