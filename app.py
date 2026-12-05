import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import streamlit as st
import torch
from PIL import Image
from torch import nn
from torchvision import models, transforms

from src.feature_extraction import (
    FEATURE_NAMES,
    extract_features_from_pil,
    features_dict_to_array,
)

# Konfigurasi halaman Streamlit
st.set_page_config(
    page_title="Klasifikasi Kematangan Buah — CNN vs Random Forest",
    page_icon="🍅",
    layout="wide",
)

MODELS_DIR = Path("models")
PLOTS_DIR = Path("outputs/plots")
METRICS_FILE = Path("outputs/metrics/summary_metrics.json")

FRUIT_OPTIONS = {
    "Tomat": "tomat",
    "Pisang": "pisang",
    "Kelapa Sawit": "sawit",
}

LABEL_DISPLAY_MAP = {
    "unripe": "Mentah",
    "ripe": "Matang",
    "old": "Terlalu Matang",
    "overripe": "Terlalu Matang",
    "damaged": "Rusak / Busuk",
    "rotten": "Busuk",
    "belum masak": "Mentah",
    "masak": "Matang",
    "terlalu masak": "Terlalu Matang",
}


def to_indonesian_label(label: str) -> str:
    return LABEL_DISPLAY_MAP.get(label.strip().lower(), label)

PLOT_CAPTIONS = {
    "01_distribusi_kelas.png": "1. Distribusi Jumlah Citra per Level Kematangan & Jenis Buah",
    "02_sampel_citra.png": "2. Sampel Citra Representatif (4 Level Kematangan)",
    "03_distribusi_fitur_warna.png": "3. Distribusi Fitur Warna (Hue Mean) Antar Level Kematangan",
    "04_correlation_heatmap.png": "4. Correlation Heatmap 17 Fitur Citra (RGB, HSV, GLCM)",
    "05_cnn_learning_curves.png": "5. Kurva Training & Validation CNN (MobileNetV3)",
    "06_confusion_matrix_comparison.png": "6. Confusion Matrix Perbandingan CNN vs Random Forest",
    "07_perbandingan_metrik.png": "7. Perbandingan Metrik Evaluasi (Accuracy, Precision, Recall, F1, ROC-AUC)",
    "08_rf_feature_importance.png": "8. Top 10 Feature Importance pada Random Forest",
}

CNN_TRANSFORM = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


@st.cache_resource
def load_fruit_models(fruit_key: str):
    """Memuat daftar kelas, model CNN (MobileNetV3), dan model Random Forest untuk 1 jenis buah."""
    classes_path = MODELS_DIR / f"classes_{fruit_key}.json"
    cnn_path = MODELS_DIR / f"cnn_{fruit_key}.pth"
    rf_path = MODELS_DIR / f"rf_{fruit_key}.joblib"

    if not (classes_path.exists() and cnn_path.exists() and rf_path.exists()):
        return None, None, None

    with open(classes_path, "r", encoding="utf-8") as f:
        raw_class_names = json.load(f)
    class_names = [to_indonesian_label(c) for c in raw_class_names]

    # Muat arsitektur MobileNetV3-Small tanpa mengunduh bobot ImageNet ulang
    cnn_model = models.mobilenet_v3_small(weights=None)
    in_features = cnn_model.classifier[3].in_features
    cnn_model.classifier[3] = nn.Linear(in_features, len(class_names))
    cnn_model.load_state_dict(torch.load(cnn_path, map_location="cpu"))
    cnn_model.eval()

    rf_model = joblib.load(rf_path)
    return class_names, cnn_model, rf_model


def predict_with_cnn(image: Image.Image, cnn_model: nn.Module, class_names: list):
    tensor = CNN_TRANSFORM(image.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        outputs = cnn_model(tensor)
        probs = torch.softmax(outputs, dim=1).numpy()[0]
    pred_idx = int(np.argmax(probs))
    return class_names[pred_idx], float(probs[pred_idx]), probs


def predict_with_rf(image: Image.Image, rf_model, class_names: list):
    feat_dict = extract_features_from_pil(image)
    feat_array = features_dict_to_array(feat_dict)
    probs = rf_model.predict_proba(feat_array)[0]
    pred_idx = int(np.argmax(probs))
    return class_names[pred_idx], float(probs[pred_idx]), probs, feat_dict


# --- HEADER ---
st.title("🍅🍌🌴 Dashboard Klasifikasi Kematangan Buah")
st.caption(
    "Perbandingan Kinerja CNN (MobileNetV3) dan Random Forest dalam Klasifikasi Kematangan "
    "Buah Tomat, Pisang, dan Kelapa Sawit Berdasarkan Citra Digital"
)

tab_demo, tab_metrics, tab_plots, tab_about = st.tabs([
    "🔍 Prediksi Langsung",
    "📊 Perbandingan Metrik",
    "🖼️ Galeri Visualisasi (8 Grafik)",
    "ℹ️ Tentang Proyek",
])

# --- TAB 1: PREDIKSI LANGSUNG ---
with tab_demo:
    st.subheader("Uji Coba Prediksi Kematangan Buah (CNN vs Random Forest)")
    selected_label = st.selectbox("Pilih Jenis Buah:", list(FRUIT_OPTIONS.keys()))
    fruit_key = FRUIT_OPTIONS[selected_label]

    class_names, cnn_model, rf_model = load_fruit_models(fruit_key)

    if cnn_model is None or rf_model is None:
        st.warning(
            f"Model untuk **{selected_label}** belum ditemukan di folder `models/`. "
            "Jalankan notebook `notebooks/training_colab.ipynb` di Google Colab terlebih dahulu, "
            "lalu ekstrak file `hasil_training_ml.zip` ke folder root project ini."
        )
    else:
        st.success(f"Model **{selected_label}** siap digunakan ({len(class_names)} kelas: {', '.join(class_names)}).")
        uploaded_file = st.file_uploader(
            f"Unggah gambar buah {selected_label.lower()} (.jpg, .jpeg, .png, .webp)",
            type=["jpg", "jpeg", "png", "webp"],
        )

        if uploaded_file is not None:
            image = Image.open(uploaded_file).convert("RGB")
            col_img, col_cnn, col_rf = st.columns([1, 1, 1])

            with col_img:
                st.image(image, caption="Citra Input", use_container_width=True)

            cnn_pred, cnn_conf, cnn_probs = predict_with_cnn(image, cnn_model, class_names)
            rf_pred, rf_conf, rf_probs, feat_dict = predict_with_rf(image, rf_model, class_names)

            with col_cnn:
                st.markdown("### 🧠 CNN (MobileNetV3)")
                st.metric("Prediksi Kematangan", cnn_pred, f"Confidence: {cnn_conf * 100:.2f}%")
                df_cnn_prob = pd.DataFrame({"Kelas": class_names, "Probabilitas": cnn_probs}).set_index("Kelas")
                st.bar_chart(df_cnn_prob)

            with col_rf:
                st.markdown("### 🌲 Random Forest (17 Fitur)")
                st.metric("Prediksi Kematangan", rf_pred, f"Confidence: {rf_conf * 100:.2f}%")
                df_rf_prob = pd.DataFrame({"Kelas": class_names, "Probabilitas": rf_probs}).set_index("Kelas")
                st.bar_chart(df_rf_prob)

            with st.expander("Lihat 17 Fitur Citra Hasil Ekstraksi (Input Random Forest)"):
                df_feat_view = pd.DataFrame(
                    [{"Fitur": k, "Nilai": round(v, 5)} for k, v in feat_dict.items()]
                )
                st.dataframe(df_feat_view, use_container_width=True, hide_index=True)

# --- TAB 2: PERBANDINGAN METRIK ---
with tab_metrics:
    st.subheader("Ringkasan Evaluasi CNN vs Random Forest")
    if not METRICS_FILE.exists():
        st.info(
            "File `outputs/metrics/summary_metrics.json` belum tersedia. "
            "Jalankan training di Google Colab lalu ekstrak hasilnya ke folder `outputs/`."
        )
    else:
        with open(METRICS_FILE, "r", encoding="utf-8") as f:
            summary = json.load(f)

        k1, k2, k3 = st.columns(3)
        k1.metric("Total Dataset", f"{summary.get('total_images', 0):,} gambar")
        k2.metric("Jumlah Fitur Ekstraksi", f"{summary.get('feature_count', 17)} fitur")
        k3.metric("Model Terpisah", f"{len(summary.get('fruits', {}))} jenis buah")

        rows = []
        for f_key, f_data in summary.get("fruits", {}).items():
            for algo_key, algo_label in [("cnn", "CNN (MobileNetV3)"), ("random_forest", "Random Forest")]:
                m = f_data[algo_key]
                rows.append({
                    "Buah": f_key.capitalize(),
                    "Algoritma": algo_label,
                    "Jumlah Data": f_data["num_images"],
                    "Accuracy": round(m["accuracy"], 4),
                    "Precision": round(m["precision"], 4),
                    "Recall": round(m["recall"], 4),
                    "F1-Score": round(m["f1_score"], 4),
                    "ROC-AUC": round(m["roc_auc"], 4),
                })

        df_summary = pd.DataFrame(rows)
        st.dataframe(df_summary, use_container_width=True, hide_index=True)

        st.divider()
        st.subheader("📝 Analisis & Interpretasi Hasil")
        st.markdown(
            """
            1. **Mengapa CNN (MobileNetV3) dan Random Forest Dipilih?**
               Keduanya mewakili dua paradigma berbeda dalam pengolahan citra: **CNN (MobileNetV3-Small)** adalah model *deep learning* ringan yang mempelajari pola spasial langsung dari piksel citra melalui *transfer learning*, sedangkan **Random Forest** adalah model *machine learning* klasik berbasis *ensemble decision tree* yang bekerja pada 17 fitur warna (RGB/HSV) dan tekstur (GLCM) hasil ekstraksi manual. Perbandingan ini menguji sejauh mana fitur manual mampu menyaingi ekstraksi fitur otomatis pada citra buah.
            2. **Bagaimana Data & Fitur Memengaruhi Hasil?**
               - **Keunggulan CNN (92,67%–94,67%):** CNN unggul konsisten di ketiga buah karena mampu mengenali pola lokal seperti bercak busuk, retakan kulit, dan gradasi warna tidak merata.
               - **Performa Random Forest pada Pisang (90,00%):** Pada pisang, perubahan tingkat kematangan sangat ditentukan oleh warna kulit yang seragam (hijau → kuning → cokelat), sehingga fitur saturasi HSV (`s_mean` dan `s_std`) mampu membedakan kelas dengan sangat baik.
               - **Tantangan Random Forest pada Tomat (79,33%) & Sawit (82,00%):** Pada tomat, sebagian besar kesalahan terjadi antara kelas *Rusak / Busuk* dan *Terlalu Matang* karena rata-rata warna globalnya mirip, padahal secara visual terdapat cacat fisik lokal yang hanya mudah ditangkap oleh CNN. Pada sawit, pencahayaan luar ruang (*outdoor*) dan bentuk tandan yang kompleks membuat fitur warna global lebih mudah tumpang tindih antara *Matang* dan *Terlalu Matang*.
            3. **Manfaat Praktis:**
               Model **CNN (MobileNetV3)** yang ringan (~6,2 MB per buah) sangat layak diterapkan pada sistem sortir pasca-panen otomatis di gudang atau perkebunan berbasis kamera/edge device, sementara **Random Forest** tetap berguna sebagai baseline cepat dan interpretatif untuk mengetahui fitur warna/tekstur mana yang paling dominan menentukan kematangan.
            """
        )

# --- TAB 3: GALERI VISUALISASI ---
with tab_plots:
    st.subheader("Visualisasi EDA & Evaluasi Model")
    available_plots = sorted(PLOTS_DIR.glob("*.png"))
    if not available_plots:
        st.info(
            "Belum ada grafik PNG di folder `outputs/plots/`. "
            "Jalankan notebook Colab dan ekstrak hasilnya ke `outputs/plots/`."
        )
    else:
        for plot_path in available_plots:
            caption = PLOT_CAPTIONS.get(plot_path.name, plot_path.name)
            st.markdown(f"#### {caption}")
            st.image(str(plot_path), use_container_width=True)
            st.divider()

# --- TAB 4: TENTANG PROYEK ---
with tab_about:
    st.subheader("Informasi Proyek Akhir Machine Learning")
    st.markdown(
        """
        - **Judul Resmi:** *Perbandingan Kinerja CNN dan Random Forest dalam Klasifikasi Kematangan Buah Tomat Berdasarkan Citra Digital* (mencakup 3 objek: **Tomat, Pisang, dan Kelapa Sawit**).
        - **Arsitektur:** 3 model terpisah per jenis buah, masing-masing memiliki **4 level kematangan**.
        - **6 Tahapan Preprocessing:**
          1. Validasi & pembersihan citra (hapus file rusak/korup).
          2. Resizing seragam ke `224x224` piksel.
          3. Konversi ruang warna (`RGB`, `HSV`, dan `Grayscale`).
          4. Normalisasi piksel `[0, 1]` dan normalisasi ImageNet.
          5. Data Augmentation (flip horizontal, rotasi, color jitter) pada data latih CNN.
          6. Label Encoding & Stratified Split (`70%` Train / `15%` Val / `15%` Test).
        - **17 Fitur Ekstraksi untuk Random Forest:**
        """
    )
    st.code(", ".join(FEATURE_NAMES))
