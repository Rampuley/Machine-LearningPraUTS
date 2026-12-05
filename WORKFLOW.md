# Workflow Proyek Akhir Machine Learning

## 1. Identitas & Judul Proyek
- **Mata Kuliah:** Machine Learning
- **Bentuk Kegiatan:** Proyek Akhir Kelompok (3–4 Mahasiswa)
- **Judul Resmi:** *"Perbandingan Kinerja CNN dan Random Forest dalam Klasifikasi Kematangan Buah Tomat Berdasarkan Citra Digital"* *(dengan cakupan 3 objek buah: Tomat, Pisang, dan Kelapa Sawit)*
- **Arsitektur Model:** 3 model terpisah per jenis buah (Tomat, Pisang, Sawit), masing-masing membandingkan **CNN (PyTorch — Transfer Learning MobileNetV3)** vs **Random Forest (12+ Fitur Ekstraksi)** dengan **4 level kematangan**.
- **Lingkungan Training:** **Google Colab** (GPU T4) untuk preprocessing, EDA, dan pelatihan model; hasil model & grafik diunduh ke project lokal untuk dashboard web.
- **Sumber Dataset:** **Kaggle** (1.000 gambar per buah, total **3.000 gambar**).
- **Target Luaran:** Source Code Python, Dashboard Web **Streamlit** (localhost), Repository **GitHub** (lengkap dengan `.gitignore` & `README.md`), Laporan (BAB I–V + Lampiran), dan Bahan Presentasi.

---

## 2. Ketentuan Teknis (Versi Terbaru)
| Komponen | Ketentuan Awal (Poster) | Ketentuan Terbaru (Wajib) | Rencana Implementasi |
| :--- | :--- | :--- | :--- |
| **Dataset** | Minimal 500 record | Minimal **1.000** data | **3.000 gambar** (1.000 Tomat, 1.000 Pisang, 1.000 Sawit) dari Kaggle |
| **Fitur / Atribut** | Minimal 5 fitur | Minimal **10** fitur | **17 fitur citra** untuk Random Forest (6 RGB + 6 HSV + 5 tekstur GLCM) |
| **Preprocessing** | Minimal 3 tahapan | Minimal **5** tahapan | 6 tahapan terstruktur (pembersihan, resize, konversi warna, normalisasi, augmentasi, split/encoding) |
| **Visualisasi** | Minimal 4 visualisasi | Minimal **7** visualisasi | 8 visualisasi (EDA distribusi, sampel citra, distribusi fitur, heatmap, learning curve, confusion matrix, perbandingan metrik, feature importance) |
| **Algoritma** | Minimal 2 algoritma | Minimal **2** algoritma | **CNN** (citra langsung) vs **Random Forest** (fitur ekstraksi) |
| **Evaluasi** | Sesuai kasus | Classification Metrics | Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC |

---

## 3. Tahapan Pengerjaan (Workflow)

### Tahap 1: Identifikasi Masalah & Pengumpulan Dataset
1. Menentukan 4 label kelas kematangan yang konsisten (atau disesuaikan dengan dataset) untuk masing-masing buah: Tomat, Pisang, dan Sawit.
2. Mengunduh dataset publik dari Kaggle / Roboflow dan memverifikasi jumlah data (~600 gambar per buah, total ≥ 1.000 gambar).
3. Menyusun struktur folder dataset mentah (`data/raw/{tomat,pisang,sawit}/{kelas_1..4}`).

### Tahap 2: Preprocessing Data (Minimal 5 Tahapan)
1. **Data Cleaning & Validasi:** Menghapus gambar rusak/korup, cek dimensi & format file, serta deduplikasi jika perlu.
2. **Resizing:** Menyeragamkan ukuran seluruh citra (misal `224×224` piksel).
3. **Color Space Conversion:** Konversi RGB ke HSV / Grayscale untuk kebutuhan ekstraksi fitur.
4. **Normalisasi:** Menskalakan nilai piksel ke rentang `[0, 1]`.
5. **Data Augmentation:** Rotasi, flip horizontal, zoom/brightness adjustment pada data latih untuk memperkaya variasi dan menyeimbangkan kelas.
6. **Label Encoding & Stratified Split:** Mengubah label teks ke numerik dan membagi data menjadi Train / Validation / Test secara proporsional.

### Tahap 3: Ekstraksi Fitur (Minimal 10 Fitur untuk Random Forest & EDA)
Karena Random Forest membutuhkan input tabular, setiap citra diekstrak menjadi minimal 10 fitur numerik, misalnya:
- **Fitur Warna (6–12 fitur):** Mean & Std dari kanal `R, G, B` dan/atau `H, S, V`.
- **Fitur Tekstur GLCM (5 fitur):** `Contrast`, `Dissimilarity`, `Homogeneity`, `Energy`, `Correlation`.
- Menyimpan hasil ekstraksi ke file `.csv` agar dapat dianalisis dan dipakai ulang.

### Tahap 4: Exploratory Data Analysis (EDA) & Visualisasi (Minimal 7)
1. **Visualisasi 1:** Bar chart distribusi jumlah gambar per kelas & per jenis buah.
2. **Visualisasi 2:** Grid sampel citra representatif dari 4 level kematangan tiap buah.
3. **Visualisasi 3:** Boxplot / Violin plot distribusi fitur warna (HSV/RGB) antar tingkat kematangan.
4. **Visualisasi 4:** Correlation Heatmap antar fitur hasil ekstraksi (10+ fitur).

### Tahap 5: Pemodelan & Pelatihan (CNN vs Random Forest)
Untuk masing-masing buah (Tomat, Pisang, Sawit):
1. **Model Random Forest:**
   - Dilatih menggunakan dataset fitur tabular (10+ fitur hasil ekstraksi).
   - Opsional: Tuning hyperparameter dasar (`n_estimators`, `max_depth`).
2. **Model CNN:**
   - Dilatih langsung menggunakan citra yang sudah di-resize dan dinormalisasi (bisa CNN kustom sederhana atau Transfer Learning seperti MobileNetV2/V3 sesuai kesepakatan).
   - Menyimpan model terbaik (`.h5` / `.keras` atau `.pth`, dan `.pkl`/`.joblib` untuk Random Forest).

### Tahap 6: Evaluasi, Perbandingan & Visualisasi Lanjutan
Menghitung **Accuracy, Precision, Recall, F1-Score, Confusion Matrix, dan ROC-AUC** pada data uji, lalu membuat visualisasi lanjutan:
5. **Visualisasi 5:** Grafik Training & Validation Accuracy/Loss per epoch (CNN).
6. **Visualisasi 6:** Confusion Matrix perbandingan CNN vs Random Forest.
7. **Visualisasi 7:** Bar chart perbandingan skor metrik (Accuracy, Precision, Recall, F1-Score, ROC-AUC) antara CNN dan Random Forest.
8. **Visualisasi 8:** Feature Importance dari Random Forest (fitur warna/tekstur mana yang paling berpengaruh).

### Tahap 7: Pembuatan Dashboard Web Streamlit (Localhost)
1. Membangun aplikasi `app.py` menggunakan **Streamlit** yang dapat dijalankan secara lokal (`streamlit run app.py`).
2. Fitur utama dashboard:
   - Pilih jenis buah (Tomat / Pisang / Sawit).
   - Upload gambar buah → tampilkan hasil prediksi tingkat kematangan + probabilitas dari **CNN** dan **Random Forest** secara berdampingan.
   - Halaman ringkasan EDA, visualisasi, dan tabel perbandingan performa kedua algoritma.

### Tahap 8: Dokumentasi, GitHub & Laporan Akhir
1. Merapikan struktur repositori, `requirements.txt`, dan `README.md`, lalu push ke **GitHub**.
2. Menyusun Laporan (BAB I–V + Lampiran) dan materi presentasi berdasarkan hasil eksperimen dan analisis interpretasi.
