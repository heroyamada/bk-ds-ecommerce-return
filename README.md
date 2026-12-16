# Capstone Project Bimbingan Karir Data Science — Prediksi Pengajuan Retur Pesanan E-Commerce

**Nama:** Yuda Fuji Hermansyah  
**NIM:** A11.2023.14908  
**Program:** Bimbingan Karir Data Science — Universitas Dian Nuswantoro (2026–2027)  
**Live Streamlit Cloud:** https://bk-ds-ecommerce-return-yuda.streamlit.app/

Proyek akhir *end-to-end* Data Science untuk memprediksi pengajuan retur pesanan e-commerce (`return_requested`) menggunakan dataset `BK_DS_Ecommerce_Return.csv`.

## Struktur Repositori
- `Capstone_BK_DS_Ecommerce_Return.ipynb` — Notebook lengkap Google Colab (EDA, Audit Kualitas Data, 9 Model = 3 Kategori × 3 Skenario, Interpretasi Feature Importance, dan Ekspor Model).
- `app.py` — Aplikasi web interaktif Streamlit Cloud untuk simulasi & prediksi retur pesanan secara *real-time*.
- `models/best_return_model.joblib` — *Full Pipeline* terbaik (`ColumnTransformer` + `RandomForestClassifier` hasil *Hyperparameter Tuning*).
- `models/model_metadata.json` — Ringkasan metrik 9 model, *feature importance*, dan konfigurasi fitur aplikasi.
- `requirements.txt` — Daftar dependensi Python untuk deployment Streamlit Cloud.
- `PANDUAN_PRESENTASI_DOSEN.md` — Panduan penjelasan teknis lengkap untuk presentasi video & tanya-jawab dosen.

## Ringkasan Hasil 9 Model (Test Set)

| Skenario | Kategori Model | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **1. Direct Modeling** *(raw + leakage)* | Konvensional | Logistic Regression | 0.8686 | 0.7962 | 0.6376 | 0.7081 | 0.9044 |
| **1. Direct Modeling** *(raw + leakage)* | Ensemble Bagging | Random Forest | 0.9412 | 0.9361 | 0.8208 | 0.8747 | 0.9721 |
| **1. Direct Modeling** *(raw + leakage)* | Ensemble Voting | Voting (LR+DT+KNN) | 0.8850 | 0.8534 | 0.6520 | 0.7392 | 0.9084 |
| **2. Preprocessing** *(anti-leakage)* | Konvensional | Logistic Regression | 0.8205 | 0.6055 | 0.8090 | 0.6926 | 0.8980 |
| **2. Preprocessing** *(anti-leakage)* | Ensemble Bagging | Random Forest | 0.8528 | 0.8097 | 0.5376 | 0.6462 | 0.8907 |
| **2. Preprocessing** *(anti-leakage)* | Ensemble Voting | Voting (LR+DT+KNN) | 0.8301 | 0.6738 | 0.6211 | 0.6464 | 0.8743 |
| **3. Hyperparameter Tuning** | Konvensional | Logistic Regression | 0.8439 | 0.6698 | 0.7411 | 0.7037 | 0.8983 |
| **3. Hyperparameter Tuning** | **Ensemble Bagging** | **Random Forest (Terbaik)** | **0.8481** | **0.6754** | **0.7557** | **0.7133** | **0.8973** |
| **3. Hyperparameter Tuning** | Ensemble Voting | Voting (LR+DT+KNN) | 0.8523 | 0.6964 | 0.7255 | 0.7106 | 0.8987 |

## Menjalankan Aplikasi Secara Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Deployment ke Streamlit Cloud
1. Push repositori ini ke GitHub.
2. Buka [share.streamlit.io](https://share.streamlit.io), pilih repositori ini, branch `main`, dan main file path `app.py`.
3. Klik **Deploy**.
