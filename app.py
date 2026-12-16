import json
import os
import joblib
import numpy as np
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Prediksi Retur Pesanan E-Commerce | Capstone BK DS UDINUS",
    page_icon="📦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom subtle CSS styling
st.markdown(
    """
    <style>
    .metric-card {
        background-color: #f8f9fa;
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px 18px;
        margin-bottom: 10px;
    }
    .risk-high {
        background-color: #fde8e8;
        border-left: 6px solid #e02424;
        padding: 16px;
        border-radius: 8px;
        color: #771d1d;
    }
    .risk-low {
        background-color: #def7ec;
        border-left: 6px solid #0e9f6e;
        padding: 16px;
        border-radius: 8px;
        color: #03543f;
    }
    </style>
    """,
    unsafe_allow_html=True
)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "models", "best_return_model.joblib")
META_PATH = os.path.join(BASE_DIR, "models", "model_metadata.json")


@st.cache_resource
def load_model():
    return joblib.load(MODEL_PATH)


@st.cache_data
def load_metadata():
    with open(META_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


model = load_model()
meta = load_metadata()

# ==============================================================================
# SIDEBAR
# ==============================================================================
with st.sidebar:
    st.title("📦 E-Commerce Return Predictor")
    st.caption("Capstone Project Bimbingan Karir Data Science — UDINUS 2026–2027")
    st.markdown("**Nama:** Yuda Fuji Hermansyah  \n**NIM:** A11.2023.14908")
    st.divider()

    st.subheader("Model Terbaik Aktif")
    st.success(f"**{meta['best_model_name']}**")
    bm = meta["best_metrics"]
    col_s1, col_s2 = st.columns(2)
    col_s1.metric("F1-Score", f"{bm['f1_score']:.4f}")
    col_s2.metric("Recall", f"{bm['recall']:.4f}")
    col_s3, col_s4 = st.columns(2)
    col_s3.metric("Accuracy", f"{bm['accuracy']:.4f}")
    col_s4.metric("ROC-AUC", f"{bm['roc_auc']:.4f}")

    st.divider()
    st.subheader("Ringkasan Dataset")
    ds = meta["dataset_summary"]
    st.write(f"- **Data Mentah:** {ds['raw_rows']:,} baris")
    st.write(f"- **Duplikat Dihapus:** {ds['hidden_duplicates_removed']:,} baris")
    st.write(f"- **Data Bersih:** {ds['clean_rows']:,} baris")
    st.write(f"- **Rasio Retur:** {ds['return_rate_pct']}% (Imbalance 3:1)")

    st.divider()
    st.info(
        "Pipeline mencakup imputasi median/modus, RobustScaler, OrdinalEncoder, "
        "OneHotEncoder, dan Random Forest teroptimasi (anti-data leakage)."
    )

# ==============================================================================
# HEADER & TABS
# ==============================================================================
st.title("📦 Sistem Prediksi Pengajuan Retur Pesanan E-Commerce")
st.markdown("*Capstone Project Bimbingan Karir Data Science | Oleh: Yuda Fuji Hermansyah | A11.2023.14908*")
st.divider()
st.markdown(
    "Aplikasi ini memprediksi probabilitas suatu pesanan diajukan retur (`return_requested`) "
    "menggunakan **Pipeline Machine Learning Anti-Data Leakage** terbaik dari eksperimen 9 model."
)

tab1, tab2, tab3 = st.tabs([
    "🔮 Prediksi Pesanan",
    "📊 Evaluasi 9 Model & Feature Importance",
    "📘 Panduan Fitur & Metodologi"
])

# ==============================================================================
# TAB 1: PREDICTION FORM
# ==============================================================================
with tab1:
    st.subheader("Simulasi & Input Data Pesanan")

    # Preset buttons for quick live demo
    if "preset" not in st.session_state:
        st.session_state.preset = "normal"

    pcol1, pcol2, pcol3, _ = st.columns([1.3, 1.3, 1.3, 3])
    if pcol1.button("🔴 Preset Risiko Tinggi", use_container_width=True):
        st.session_state.preset = "high"
    if pcol2.button("🟢 Preset Risiko Rendah", use_container_width=True):
        st.session_state.preset = "low"
    if pcol3.button("⚪ Reset Default", use_container_width=True):
        st.session_state.preset = "normal"

    # Determine preset values
    is_high = st.session_state.preset == "high"
    is_low = st.session_state.preset == "low"

    cat_opts = meta["categorical_options"]
    num_defs = meta["numeric_defaults"]

    with st.form("prediction_form"):
        st.markdown("#### 1. Interaksi Layanan & Kepuasan Pelanggan *(Faktor Paling Berpengaruh)*")
        c1, c2, c3, c4 = st.columns(4)
        support_contact_count = c1.number_input(
            "Jumlah Kontak CS (support_contact_count)",
            min_value=0, max_value=15,
            value=5 if is_high else (0 if is_low else int(num_defs["support_contact_count"])),
            step=1,
            help="Frekuensi pelanggan menghubungi layanan dukungan untuk pesanan ini."
        )
        survey_satisfaction_score = c2.slider(
            "Skor Survei Kepuasan (1–10)",
            min_value=1.0, max_value=10.0,
            value=3.2 if is_high else (8.5 if is_low else float(num_defs["survey_satisfaction_score"])),
            step=0.1
        )
        order_amount_hike_pct = c3.slider(
            "Kenaikan Nilai Pesanan (%)",
            min_value=11.0, max_value=30.0,
            value=12.0 if is_high else (22.0 if is_low else float(num_defs["order_amount_hike_pct"])),
            step=0.1
        )
        customer_rating = c4.slider(
            "Rating Pelanggan (1–5)",
            min_value=1, max_value=5,
            value=2 if is_high else (5 if is_low else int(num_defs["customer_rating"])),
            step=1
        )

        st.markdown("#### 2. Karakteristik Pelanggan & Pesanan")
        c5, c6, c7, c8 = st.columns(4)
        customer_segment = c5.selectbox(
            "Segmen Pelanggan",
            options=cat_opts["customer_segment"],
            index=cat_opts["customer_segment"].index("Premium" if is_high else "Consumer")
        )
        order_priority = c6.selectbox(
            "Prioritas Pesanan",
            options=["Low", "Normal", "High", "Urgent"],
            index=0 if is_high else (3 if is_low else 1)
        )
        order_value_band = c7.selectbox(
            "Rentang Nilai Pesanan (USD)",
            options=["10-49", "50-99", "100-499", "500-999", "1000+"],
            index=4 if is_high else 1
        )
        product_category = c8.selectbox(
            "Kategori Produk",
            options=cat_opts["product_category"],
            index=cat_opts["product_category"].index("Fashion" if is_high else "Books")
        )

        c9, c10, c11, c12 = st.columns(4)
        account_age_months = c9.number_input(
            "Usia Akun (bulan)",
            min_value=0.5, max_value=25.0,
            value=2.0 if is_high else (18.0 if is_low else float(num_defs["account_age_months"])),
            step=0.5
        )
        estimated_monthly_spend_usd = c10.number_input(
            "Estimasi Belanja Bulanan (USD)",
            min_value=20.0, max_value=800.0,
            value=180.0 if is_high else (480.0 if is_low else float(num_defs["estimated_monthly_spend_usd"])),
            step=10.0
        )
        payment_method = c11.selectbox(
            "Metode Pembayaran",
            options=cat_opts["payment_method"],
            index=cat_opts["payment_method"].index("Credit Card")
        )
        preferred_contact_channel = c12.selectbox(
            "Saluran Komunikasi Pilihan",
            options=cat_opts["preferred_contact_channel"],
            index=0
        )

        st.markdown("#### 3. Proses Gudang, Paket & Pengiriman")
        c13, c14, c15, c16 = st.columns(4)
        delivery_status = c13.selectbox(
            "Status Pengiriman",
            options=cat_opts["delivery_status"],
            index=cat_opts["delivery_status"].index("Delayed" if is_high else "Delivered")
        )
        shipping_method = c14.selectbox(
            "Metode Pengiriman",
            options=cat_opts["shipping_method"],
            index=cat_opts["shipping_method"].index("International" if is_high else "Express")
        )
        package_size = c15.selectbox(
            "Ukuran Paket",
            options=["Small", "Medium", "Large", "Oversized"],
            index=1
        )
        product_weight_kg = c16.number_input(
            "Berat Produk (kg)",
            min_value=0.1, max_value=100.0,
            value=float(num_defs["product_weight_kg"]),
            step=0.1
        )

        c17, c18, c19, c20 = st.columns(4)
        warehouse_processing_hours = c17.number_input(
            "Lama Proses Gudang (jam)",
            min_value=0.0, max_value=48.0,
            value=36.0 if is_high else (6.0 if is_low else float(num_defs["warehouse_processing_hours"])),
            step=0.5
        )
        promised_delivery_days = c18.number_input(
            "Estimasi Hari Pengiriman",
            min_value=0, max_value=20,
            value=12 if is_high else (3 if is_low else int(num_defs["promised_delivery_days"])),
            step=1
        )
        delivery_attempts = c19.selectbox(
            "Jumlah Percobaan Pengiriman",
            options=[1, 2, 3],
            index=2 if is_high else 0
        )
        locker_distance_km = c20.number_input(
            "Jarak ke Loker Paket (km)",
            min_value=0.1, max_value=35.0,
            value=float(num_defs["locker_distance_km"]),
            step=0.1
        )

        c21, c22, _, _ = st.columns(4)
        order_month = c21.slider("Bulan Pemesanan (1–12)", 1, 12, int(num_defs["order_month"]))
        day_names = ["Senin (0)", "Selasa (1)", "Rabu (2)", "Kamis (3)", "Jumat (4)", "Sabtu (5)", "Minggu (6)"]
        order_dayofweek_label = c22.selectbox("Hari Pemesanan", options=day_names, index=int(num_defs["order_dayofweek"]))
        order_dayofweek = day_names.index(order_dayofweek_label)

        submitted = st.form_submit_button("🔍 Prediksi Risiko Retur", type="primary", use_container_width=True)

    if submitted:
        input_data = pd.DataFrame([{
            "product_weight_kg": float(product_weight_kg),
            "customer_segment": customer_segment,
            "order_priority": order_priority,
            "delivery_status": delivery_status,
            "package_size": package_size,
            "product_category": product_category,
            "account_age_months": float(account_age_months),
            "order_value_band": order_value_band,
            "payment_method": payment_method,
            "promised_delivery_days": float(promised_delivery_days),
            "warehouse_processing_hours": float(warehouse_processing_hours),
            "shipping_method": shipping_method,
            "customer_rating": float(customer_rating),
            "delivery_attempts": float(delivery_attempts),
            "survey_satisfaction_score": float(survey_satisfaction_score),
            "order_amount_hike_pct": float(order_amount_hike_pct),
            "support_contact_count": int(support_contact_count),
            "locker_distance_km": float(locker_distance_km),
            "preferred_contact_channel": preferred_contact_channel,
            "estimated_monthly_spend_usd": float(estimated_monthly_spend_usd),
            "order_month": int(order_month),
            "order_dayofweek": int(order_dayofweek)
        }])

        pred_class = int(model.predict(input_data)[0])
        prob_return = float(model.predict_proba(input_data)[0][1])
        prob_no_return = 1.0 - prob_return

        st.divider()
        st.subheader("Hasil Prediksi Model")
        rcol1, rcol2 = st.columns([1.4, 1])

        with rcol1:
            if pred_class == 1:
                st.markdown(
                    f"""
                    <div class="risk-high">
                        <h3>⚠️ BERPOTENSI DIAJUKAN RETUR (Prediksi: 1)</h3>
                        <p>Probabilitas Pengajuan Retur: <strong>{prob_return*100:.2f}%</strong></p>
                        <p><strong>Rekomendasi Aksi Bisnis:</strong> Lakukan <em>proactive outreach</em> oleh tim Customer Support,
                        verifikasi kualitas pengiriman/produk, dan tawarkan solusi cepat (voucher atau penggantian parsial) untuk menekan biaya retur logistik.</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
            else:
                st.markdown(
                    f"""
                    <div class="risk-low">
                        <h3>✅ AMAN — TIDAK BERPOTENSI RETUR (Prediksi: 0)</h3>
                        <p>Probabilitas Pengajuan Retur: <strong>{prob_return*100:.2f}%</strong> (Probabilitas Aman: <strong>{prob_no_return*100:.2f}%</strong>)</p>
                        <p><strong>Rekomendasi Aksi Bisnis:</strong> Pesanan dapat diproses sesuai alur standar tanpa intervensi layanan dukungan tambahan.</p>
                    </div>
                    """,
                    unsafe_allow_html=True
                )

        with rcol2:
            fig, ax = plt.subplots(figsize=(5, 2.5))
            bars = ax.barh(
                ["Tidak Retur (0)", "Retur (1)"],
                [prob_no_return * 100, prob_return * 100],
                color=["#2A9D8F", "#E76F51"]
            )
            ax.set_xlim(0, 115)
            ax.set_xlabel("Probabilitas (%)")
            ax.set_title("Distribusi Probabilitas Prediksi")
            for bar in bars:
                w = bar.get_width()
                ax.text(w + 2, bar.get_y() + bar.get_height()/2, f"{w:.1f}%", va="center", fontweight="bold")
            plt.tight_layout()
            st.pyplot(fig)

# ==============================================================================
# TAB 2: 9 MODEL COMPARISON & FEATURE IMPORTANCE
# ==============================================================================
with tab2:
    st.subheader("Perbandingan 9 Variasi Model (3 Kategori × 3 Skenario)")
    comp_df = pd.DataFrame(meta["comparison_9_models"])

    def style_9_models(row):
        if row["Skenario"] == "3. Hyperparameter Tuning" and row["Model"] == "Random Forest":
            return ["background-color: #0f766e; color: #ffffff; font-weight: bold;"] * len(row)
        if row["Skenario"] == "1. Direct Modeling" and row["Model"] == "Random Forest":
            return ["background-color: #991b1b; color: #ffffff;"] * len(row)
        return [""] * len(row)

    styled_comp = (
        comp_df.style
        .apply(style_9_models, axis=1)
        .format({c: "{:.4f}" for c in ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]})
    )
    st.dataframe(
        styled_comp,
        use_container_width=True,
        hide_index=True
    )
    st.caption(
        "Hijau Teal = Model Terbaik Anti-Leakage (Random Forest Tuned, F1 = 0.7133). "
        "Merah = Skor semu akibat Target Data Leakage (`return_reason`) & 5.842 duplikat tersembunyi pada Direct Modeling."
    )

    col_g1, col_g2 = st.columns(2)
    with col_g1:
        fig1, ax1 = plt.subplots(figsize=(7, 4.5))
        sns.barplot(data=comp_df, x="Model", y="F1-Score", hue="Skenario", ax=ax1, palette="viridis")
        ax1.set_title("Perbandingan F1-Score 9 Model", fontweight="bold")
        ax1.set_ylim(0, 1.0)
        for c in ax1.containers:
            ax1.bar_label(c, fmt="%.3f", fontsize=8, padding=2)
        ax1.legend(fontsize=8, loc="lower right")
        plt.tight_layout()
        st.pyplot(fig1)

    with col_g2:
        fi_df = pd.DataFrame(meta["top_feature_importances"]).head(10)
        fig2, ax2 = plt.subplots(figsize=(7, 4.5))
        sns.barplot(data=fi_df, x="Importance", y="Fitur", ax=ax2, palette="crest")
        ax2.set_title("Top 10 Fitur Paling Berpengaruh (Random Forest Tuned)", fontweight="bold")
        ax2.set_xlabel("Feature Importance")
        plt.tight_layout()
        st.pyplot(fig2)

    st.markdown("#### Hyperparameter Optimal Model Terbaik")
    st.json(meta["best_params"])

# ==============================================================================
# TAB 3: DOCUMENTATION
# ==============================================================================
with tab3:
    st.subheader("Metodologi Anti-Data Leakage & Ringkasan Fitur")
    st.markdown(
        """
        1. **Penghapusan Data Leakage & Noise:**
           - `return_reason` dihapus karena merupakan *Target Data Leakage* (hanya diketahui setelah pelanggan mengajukan retur).
           - **5.842 duplikat tersembunyi** (identik pada seluruh 26 fitur selain `order_id`) dihapus sebelum *train-test split*.
           - `order_id`, `product_certification` (95.28% kosong), `origin_zone_code` (40.22% kosong & 10.801 nilai unik), dan `customer_city` (102 kota berdistribusi seragam) dihapus agar model tidak *overfitting*.
        2. **Pembersihan Kualitas Data:**
           - Placeholder `?`, `-`, `tidak diisi` dikonversi ke `NaN`.
           - Bug auto-format Excel `Oct-49` pada `order_value_band` dikembalikan menjadi `10-49`.
           - Nilai korup `customer_rating` (`150`, `200`, `999`) serta `warehouse_processing_hours` negatif (`<0`) atau ekstrem (`>1000` jam) dikonversi ke `NaN` agar diimputasi aman dari data latih.
        3. **Pipeline Anti-Leakage:**
           - Seluruh imputasi (`SimpleImputer`), penskalaan tahan outlier (`RobustScaler`), dan encoding (`OrdinalEncoder` + `OneHotEncoder`) dibungkus di dalam `ColumnTransformer` + `Pipeline` dan hanya di-`fit` pada data latih.
           - Ketidakseimbangan kelas (75% vs 25%) ditangani dengan `class_weight='balanced'` dan dievaluasi dengan **Stratified 5-Fold Cross-Validation** berbasis **F1-Score**.
        """
    )
