# Klasifikasi Kematangan Buah: CNN (MobileNetV3) vs Random Forest

**Judul Proyek:** Perbandingan Kinerja CNN dan Random Forest dalam Klasifikasi Kematangan Buah Tomat Berdasarkan Citra Digital *(dengan cakupan 3 objek buah: Tomat, Pisang, dan Kelapa Sawit)*

Proyek Akhir Mata Kuliah **Machine Learning** (Program Studi Teknik Informatika, Universitas Pamulang) yang membandingkan performa **Deep Learning (CNN — PyTorch MobileNetV3-Small Transfer Learning)** dan **Machine Learning Klasik (Random Forest berbasis 17 fitur warna & tekstur)** untuk mengklasifikasikan tingkat kematangan pada 3 jenis buah (**Tomat**, **Pisang**, dan **Kelapa Sawit**).

---

## Ringkasan Pemenuhan Ketentuan Teknis
| Komponen | Ketentuan Wajib | Realisasi Proyek |
| :--- | :--- | :--- |
| **Dataset** | Minimal 1.000 data | **3.000 citra** (1.000 Tomat, 1.000 Pisang, 1.000 Kelapa Sawit) dari Kaggle |
| **Fitur / Atribut** | Minimal 10 fitur | **17 fitur numerik** (6 RGB, 6 HSV, 5 tekstur GLCM) |
| **Preprocessing** | Minimal 5 tahapan | **6 tahapan** (Validasi citra, Resize `224×224`, Konversi ruang warna, Normalisasi, Augmentasi, Label Encoding + Stratified Split 70/15/15) |
| **Visualisasi** | Minimal 7 visualisasi | **8 visualisasi PNG** di `outputs/plots/` |
| **Algoritma** | Minimal 2 algoritma | **CNN (MobileNetV3-Small)** vs **Random Forest** |
| **Metrik Evaluasi** | Classification Metrics | Accuracy, Precision, Recall, F1-Score, Confusion Matrix, ROC-AUC |
| **Pengembangan** | Opsional (Nilai Tambah) | Dashboard Web **Streamlit** (localhost) |

---

## Hasil Evaluasi Model (Test Set — 3.000 Data)

| Buah | Jumlah Data & Kelas | CNN (MobileNetV3) Acc / F1 / ROC-AUC | Random Forest (17 Fitur) Acc / F1 / ROC-AUC |
| :--- | :--- | :---: | :---: |
| **Tomat** | 1.000 (*Mentah, Matang, Terlalu Matang, Rusak / Busuk*) | **94,67%** / 94,67% / 99,67% | 79,33% / 79,16% / 95,25% |
| **Pisang** | 1.000 (*Mentah, Matang, Terlalu Matang, Busuk*) | **93,33%** / 93,35% / 99,64% | 90,00% / 89,88% / 98,21% |
| **Kelapa Sawit** | 1.000 (*Mentah, Matang, Terlalu Matang*) | **92,67%** / 92,65% / 97,99% | 82,00% / 81,85% / 92,65% |

### Ringkasan Interpretasi Utama
- **CNN (MobileNetV3)** secara konsisten unggul pada ketiga jenis buah (**92,67%–94,67%**) karena mampu mengekstrak fitur spasial lokal (bercak, retakan, bentuk, dan distribusi warna) langsung dari citra.
- **Random Forest** mencapai performa terbaiknya pada **Pisang (90,00%)** karena transisi warna kulit pisang (hijau → kuning → cokelat) tercermin kuat pada fitur saturasi HSV (`s_mean` & `s_std`). Sebaliknya, pada **Tomat (79,33%)**, kesalahan banyak terjadi antara *Rusak / Busuk* dan *Terlalu Matang* karena keduanya memiliki rata-rata warna kemerahan/gelap yang mirip, sehingga membutuhkan deteksi pola spasial seperti CNN.

---

## Struktur Folder
```text
├── WORKFLOW.md                  # Panduan & alur kerja proyek
├── README.md                    # Dokumentasi proyek
├── LAPORAN_PROYEK.md            # Laporan Proyek Akhir (BAB I–V + Lampiran)
├── requirements.txt             # Daftar library Python untuk dashboard lokal
├── .gitignore                   # Mengecualikan dataset mentah dari Git
├── notebooks/
│   └── training_colab.ipynb     # Notebook Google Colab (Preprocessing, EDA, Training, Evaluasi)
├── src/
│   └── feature_extraction.py    # Ekstraksi 17 fitur warna (RGB/HSV) & tekstur (GLCM)
├── models/                      # 6 model terlatih dari Colab (.pth, .joblib, .json)
├── outputs/
│   ├── plots/                   # 8 visualisasi PNG hasil EDA & evaluasi
│   └── metrics/                 # Ringkasan metrik JSON & CSV 17 fitur
└── app.py                       # Dashboard Web Streamlit (localhost)
```

---

## Cara Menjalankan Dashboard Web (Localhost)
1. Clone repositori ini dan masuk ke foldernya:
   ```bash
   git clone <URL_REPO_GITHUB_KAMU>
   cd Machine-Learning-PraUAS
   ```
2. Instal library yang dibutuhkan:
   ```bash
   pip install -r requirements.txt
   ```
3. Jalankan aplikasi Streamlit:
   ```bash
   python -m streamlit run app.py
   ```
4. Buka browser pada alamat `http://localhost:8501`.
