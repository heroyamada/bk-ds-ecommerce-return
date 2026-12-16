# Panduan Lengkap Penjelasan & Presentasi ke Dosen
## Capstone Project Bimbingan Karir Data Science — Prediksi Pengajuan Retur Pesanan E-Commerce

**Nama:** Yuda Fuji Hermansyah  
**NIM:** A11.2023.14908  
**Universitas Dian Nuswantoro (UDINUS) — 2026–2027**

Dokumen ini disusun khusus agar Anda dapat menjelaskan **setiap keputusan teknis secara logis, kritis, dan meyakinkan** kepada dosen/asisten penilai maupun dalam video presentasi YouTube berdurasi **10–15 menit**.

---

## 1. Ringkasan Temuan EDA & Masalah Kualitas Data (Poin Emas di Mata Dosen!)

Dataset awal terdiri dari **25.000 baris × 27 kolom** dengan target biner `return_requested` (`0` = Tidak Retur **75%**, `1` = Retur **25%**, rasio *imbalance* **3:1**).

Saat melakukan audit kualitas data secara mendalam, ditemukan **6 masalah kritis**:

1. **Target Data Leakage (`return_reason`)**:
   - `return_reason` (alasan retur) kosong pada 74,76% data.
   - Ketika `return_reason` kosong (`NaN`), **96%** pesanan tidak diretur. Ketika terisi (misalnya *Product Defect*, *Damaged Package*), **~87%** pesanan diretur.
   - **Penjelasan ke dosen**: *"Secara bisnis, alasan retur baru muncul SETELAH pelanggan mengajukan retur. Jika fitur ini dibiarkan saat training, model hanya mencontek jawaban (data leakage) sehingga skor terlihat sangat tinggi secara semu di Direct Modeling, tetapi akan gagal total di dunia nyata."*

2. **5.842 Duplikasi Tersembunyi (*Hidden Duplicate Leakage*)**:
   - Jika hanya dicek dengan `df.duplicated()`, hasilnya **0** karena setiap baris punya `order_id` unik (`ORD-000001` s.d. `ORD-025000`).
   - Namun saat dicek tanpa `order_id` (`df.drop(columns=['order_id']).duplicated()`), ditemukan **5.842 baris identik** pada seluruh 26 kolom lainnya!
   - **Penjelasan ke dosen**: *"Jika 5.842 baris identik ini tidak dihapus sebelum train-test split, data yang persis sama akan masuk ke data latih sekaligus data uji, menyebabkan kebocoran evaluasi (duplicate leakage). Setelah dihapus, tersisa 19.158 data bersih dengan proporsi target tetap 75%:25%."*

3. **Missing Value Terselubung (*Placeholder*)**:
   - Selain `NaN` eksplisit (`product_certification` 95,28%, `return_reason` 74,76%, `origin_zone_code` 40,22%, `survey_satisfaction_score` 5,90%, `order_amount_hike_pct` 5,26%, `locker_distance_km` 5,05%), hampir semua kolom kategorikal & numerik-teks menyimpan *missing value* terselubung berupa `?`, `-`, dan `tidak diisi`.

4. **Bug Konversi Excel & Format Data Salah**:
   - `order_value_band` memiliki **8.714 baris bertuliskan `Oct-49`** — ini adalah *bug* klasik Excel yang otomatis mengubah rentang angka `10-49` menjadi tanggal `Oct-49`!
   - `account_age_months` bertipe `object` dengan format campuran (`>20`, `<1`, `5 months`, `5`).
   - `product_weight_kg`, `promised_delivery_days`, `customer_rating`, dan `delivery_attempts` terbaca sebagai `object` karena mengandung `?` dan `-`.

5. **Inkonsistensi Penulisan Kategori**:
   - Terdapat spasi di awal/akhir dan perbedaan kapitalisasi (misalnya `" Consumer"`, `"CONSUMER"`, `"consumer"`, `"Consumer "` yang sebenarnya 1 kategori sama), sehingga `customer_segment` awalnya terbaca 23 kategori unik padahal aslinya hanya 4!

6. **Nilai Tidak Wajar (*Out-of-Range* & *Outlier* Ekstrem)**:
   - `customer_rating` berskala 1–5, namun ditemukan nilai korup **`150`, `200`, `999`** (total 306 baris).
   - `warehouse_processing_hours` memiliki **383 nilai negatif** (min `-42,8` jam — mustahil secara logika) dan **388 nilai ekstrem di atas 1.000 jam** (hingga `4.989` jam / 208 hari), padahal data normal seluruhnya berada pada rentang **0–48 jam**.

---

## 2. Mengapa Memilih Preprocessing Ini? (Anti-Data Leakage)

| Langkah Preprocessing | Alasan Ilmiah untuk Dijelaskan ke Dosen |
| :--- | :--- |
| **Menghapus `return_reason`, `order_id`, `product_certification`, `origin_zone_code`, `customer_city`** | `return_reason` = *target leakage*; `order_id` = ID unik; `product_certification` = 95,28% kosong; `origin_zone_code` = 40,22% kosong dengan 10.801 kode acak berdistribusi target seragam (~25%); `customer_city` = 102 kota dengan laju retur seragam ~25% yang justru menambah dimensi *noise* OHE dan menurunkan F1-Score. |
| **Pembersihan deterministik sebelum split, transformasi statistik DI DALAM `Pipeline` setelah split** | Pembersihan *row-level* (menghapus spasi, mengubah `Oct-49` → `10-49`, mengubah rating `999` → `NaN`) tidak menghitung statistik distribusi dataset. Sebaliknya, **imputasi, scaling, dan encoding** dibungkus dalam `ColumnTransformer` + `Pipeline` agar `fit()` **hanya** belajar dari `X_train`, mencegah kebocoran informasi dari `X_test`. |
| **Imputasi `SimpleImputer(strategy='median')` untuk numerik & `'most_frequent'` untuk kategorikal** | Median lebih tahan (*robust*) terhadap distribusi miring (*skewed*) seperti `product_weight_kg` dan `locker_distance_km` dibanding *mean*. |
| **Scaling dengan `RobustScaler()`** | Berbeda dengan `StandardScaler` yang memakai *mean* & *std* (sensitif terhadap *outlier*), `RobustScaler` memakai **Median dan IQR (Q3–Q1)** sehingga *outlier* alami (seperti berat paket besar hingga 292 kg) tidak merusak skala fitur bagi Logistic Regression dan KNN. |
| **Kombinasi `OrdinalEncoder` + `OneHotEncoder`** | Fitur yang punya tingkatan alami (`order_priority`: Low < Normal < High < Urgent; `package_size`: Small < Medium < Large < Oversized; `order_value_band`: 10-49 s.d. 1000+) diberi **Ordinal Encoding** agar urutan hierarkinya terjaga. Fitur tanpa urutan (`product_category`, `payment_method`, `shipping_method`, dll.) diberi **One-Hot Encoding** agar model tidak salah mengasumsikan urutan numerik. |
| **Ekstraksi `order_month` & `order_dayofweek` dari `order_date`** | Tanggal mentah (`365` kategori unik) sulit dipelajari model; memecahnya menjadi bulan dan hari menangkap pola musiman dan hari kerja/akhir pekan. |
| **Penanganan Imbalance dengan `class_weight='balanced'`** | Target memiliki rasio 3:1 (75% vs 25%). `class_weight='balanced'` memberi penalti kesalahan 3× lebih besar saat model gagal mendeteksi kelas minoritas (`return_requested = 1`), tanpa membuat data sintetis fiktif dan hanya bekerja pada proses *training*. |

---

## 3. Mengapa Memilih 3 Kategori Model Ini?

Sesuai ketentuan soal (1 Konvensional, 1 Ensemble Bagging, 1 Ensemble Voting):

1. **Model Konvensional — `Logistic Regression`**:
   - **Alasan pemilihan**: Dibanding Decision Tree tunggal (rentan *overfitting*, F1 hanya ~0.58) atau KNN tunggal (lambat & sensitif dimensi tinggi, F1 hanya ~0.57), Logistic Regression adalah *baseline* linear probabilistik yang jauh lebih stabil pada data tabular hasil OHE, langsung menghasilkan probabilitas yang terkalibrasi baik (**ROC-AUC 0.898**), dan mudah diinterpretasikan.
2. **Model Ensemble Bagging — `Random Forest`**:
   - **Alasan pemilihan**: Menggabungkan ratusan pohon keputusan melalui teknik *bootstrap aggregating* (Bagging) dan pemilihan fitur acak (`max_features='sqrt'`). Sangat efektif menangkap **interaksi non-linear** (misalnya kombinasi `support_contact_count` tinggi + `survey_satisfaction_score` rendah + status `Delayed`), tahan terhadap *noise*, serta menyediakan `feature_importances_` bawaan untuk interpretasi bisnis.
3. **Model Ensemble Voting — `VotingClassifier (Soft Voting: Logistic Regression + Decision Tree + KNN)`**:
   - **Alasan pemilihan**: Menggabungkan 3 paradigma model konvensional yang berbeda:
     - **Logistic Regression** (batas keputusan linear global),
     - **Decision Tree** (aturan partisi non-linear berbasis interaksi fitur),
     - **KNN** (pola kemiripan lokal berbasis jarak).
   - Menggunakan **`voting='soft'`** (rata-rata probabilitas berbobot) bukan `hard` agar tingkat keyakinan probabilitas masing-masing model diperhitungkan secara halus.

---

## 4. Mengapa Memakai Hyperparameter Tuning & Parameter Grid Ini?

- **Mengapa `StratifiedKFold(n_splits=5)`?**
  Karena kelas target *imbalanced* (75:25), *Stratified K-Fold* menjamin setiap *fold* validasi memiliki proporsi kelas retur 25% yang identik, sehingga estimasi skor CV tidak bias.
- **Mengapa metrik optimasi `scoring='f1'` (bukan `accuracy`)?**
  Pada data 75:25, model bodoh yang menebak "0 (Tidak Retur)" terus-menerus sudah mendapat **Accuracy 75%** namun **Recall 0%**. Metrik **F1-Score** menyeimbangkan *Precision* (agar tim CS tidak dibanjiri *false alarm*) dan *Recall* (agar pesanan yang benar-benar akan diretur tidak lolos deteksi).
- **Mengapa `GridSearchCV` untuk LR dan `RandomizedSearchCV` untuk RF & Voting?**
  Ruang pencarian Logistic Regression kecil (40 kombinasi) sehingga `GridSearchCV` cepat mengevaluasi seluruh kombinasi secara eksak. Untuk Random Forest dan Voting yang punya banyak dimensi hyperparameter, `RandomizedSearchCV(n_iter=20)` jauh lebih efisien secara komputasi dengan cakupan ruang parameter yang luas.
- **Alasan Pemilihan Parameter Kunci**:
  - **Logistic Regression**: `C` (`0.01` s.d. `10.0`) mengatur kekuatan regularisasi L2 agar koefisien OHE tidak *overfit*; `class_weight` (`1.5`, `2.0`, `2.5`, `'balanced'`) mencari titik kompromi Precision–Recall terbaik (hasil optimal: `C=0.1`, `class_weight={0:1, 1:2.0}`).
  - **Random Forest**: Pada Skenario 2 (default), `max_depth=None` dan `min_samples_leaf=1` membuat pohon tumbuh terlalu dalam sehingga *overfitting* pada kelas mayoritas (Recall hanya 53,8%). Dengan membatasi **`max_depth=15`** dan **`min_samples_leaf=10`** serta **`n_estimators=200`** dan **`class_weight='balanced'`**, Recall melonjak drastis menjadi **75,57%** dan F1 naik **+6,71 poin** (`0.6462` → **`0.7133`**)!
  - **Voting Classifier**: Memangkas Decision Tree (`max_depth`, `min_samples_leaf`), memperbesar `knn__n_neighbors` (dari 5 ke 21 agar lebih halus terhadap *noise*), serta memberi bobot suara lebih tinggi ke LR (`weights`) mengangkat F1 dari `0.6464` → **`0.7106`** (+6,42 poin)!

---

## 5. Perbandingan 9 Model & Alasan Pemilihan Model Terbaik

| Skenario | Model | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| 1. Direct *(Leakage)* | Logistic Regression | 0.8686 | 0.7962 | 0.6376 | 0.7081 | 0.9044 |
| 1. Direct *(Leakage)* | Random Forest | 0.9412 | 0.9361 | 0.8208 | 0.8747 | 0.9721 |
| 1. Direct *(Leakage)* | Voting (LR+DT+KNN) | 0.8850 | 0.8534 | 0.6520 | 0.7392 | 0.9084 |
| 2. Preprocessing | Logistic Regression | 0.8205 | 0.6055 | 0.8090 | 0.6926 | 0.8980 |
| 2. Preprocessing | Random Forest | 0.8528 | 0.8097 | 0.5376 | 0.6462 | 0.8907 |
| 2. Preprocessing | Voting (LR+DT+KNN) | 0.8301 | 0.6738 | 0.6211 | 0.6464 | 0.8743 |
| 3. Tuning | Logistic Regression | 0.8439 | 0.6698 | 0.7411 | 0.7037 | 0.8983 |
| **3. Tuning** | **Random Forest (Terbaik)** | **0.8481** | **0.6754** | **0.7557** | **0.7133** | **0.8973** |
| 3. Tuning | Voting (LR+DT+KNN) | 0.8523 | 0.6964 | 0.7255 | 0.7106 | 0.8987 |

**Mengapa memilih Random Forest (Hyperparameter Tuning) sebagai Model Terbaik?**
1. Meraih **F1-Score tertinggi (0.7133)** di antara seluruh model anti-data leakage.
2. Memiliki **Recall tertinggi di antara model tuned (75,57%)** dengan Precision tetap terjaga baik (67,54%) dan Accuracy 84,81% — artinya perusahaan dapat mendeteksi lebih dari 3 dari 4 pesanan yang berpotensi diretur.
3. Lebih cepat saat inferensi di Streamlit Cloud dibanding Voting (yang memuat KNN berbasis jarak) serta memiliki **interpretabilitas tinggi** melalui `feature_importances_`.

---

## 6. Interpretasi Bisnis (Top 4 Faktor Utama Retur)

1. **`support_contact_count` (34,79%)** — Pemicu #1. Pelanggan yang menghubungi CS ≥ 3 kali memiliki risiko retur sangat tinggi. **Aksi bisnis**: Buat sistem *early warning* otomatis ke tim CS senior begitu kontak mencapai ≥ 2 kali.
2. **`survey_satisfaction_score` (17,73%)** — Kepuasan survei rendah (< 5) kuat berkorelasi dengan retur. **Aksi bisnis**: Kirim survei cepat pasca-terima dan berikan *voucher* kompensasi otomatis bagi skor rendah.
3. **`order_amount_hike_pct` (17,46%)** — Kenaikan nilai pesanan yang kecil/stagnan berkorelasi lebih tinggi dengan retur dibanding pelanggan loyal yang nilai belanjanya meningkat.
4. **`customer_rating` (5,19%)** — Rating 1–2 menjadi sinyal kuat ketidakpuasan produk/pengiriman.

---

## 7. Susunan Presentasi Video YouTube (10–15 Menit)

1. **Menit 00:00 – 03:00 | Latar Belakang & EDA**: Jelaskan konteks bisnis retur e-commerce, rasio *imbalance* 75:25, lalu pamerkan **6 temuan audit kualitas data** (terutama *hidden duplicates* 5.842 baris, *data leakage* `return_reason`, dan bug Excel `Oct-49`).
2. **Menit 03:00 – 06:30 | Preprocessing Anti-Leakage & 3 Model**: Tunjukkan bagaimana `Pipeline` + `ColumnTransformer` mencegah *data leakage*, alasan `RobustScaler` + OHE/Ordinal + `class_weight='balanced'`, serta alasan memilih Logistic Regression, Random Forest, dan Soft Voting (LR+DT+KNN).
3. **Menit 06:30 – 10:30 | Evaluasi 9 Model, Tuning & Interpretasi**: Jelaskan fenomena skor semu Direct Modeling vs Preprocessing, lalu tunjukkan lonjakan F1 & Recall setelah *Hyperparameter Tuning* (terutama Random Forest dari 0.6462 → 0.7133), serta bahas Top Feature Importance & rekomendasi bisnis.
4. **Menit 10:30 – 13:30 | Demo Live Streamlit Cloud**: Buka URL Streamlit Cloud publik, klik **Preset Risiko Tinggi** → tunjukkan hasil Prediksi 1 (Probabilitas ~91%), lalu klik **Preset Risiko Rendah** → tunjukkan Prediksi 0 (Probabilitas ~10%), serta tunjukkan tab Evaluasi 9 Model & Feature Importance.
5. **Menit 13:30 – 14:30 | Penutup & Kesimpulan**.
