# LAPORAN PROYEK AKHIR MATA KULIAH MACHINE LEARNING

## Judul Proyek
**Perbandingan Kinerja CNN dan Random Forest dalam Klasifikasi Kematangan Buah Tomat Berdasarkan Citra Digital**  
*(Cakupan Objek: Buah Tomat, Pisang, dan Kelapa Sawit)*

---

## Identitas Penyusun
- **Mata Kuliah:** Machine Learning
- **Program Studi:** Teknik Informatika (Semester 5)
- **Perguruan Tinggi:** Universitas Pamulang
- **Anggota Kelompok:**
  1. Raffly Andieka Putra (NIM: `241011402210`)
  2. *[Nama Anggota 2 — NIM]*
  3. *[Nama Anggota 3 — NIM]*
  4. *[Nama Anggota 4 — NIM (jika ada)]*

---

# BAB I  
# PENDAHULUAN

## 1.1 Latar Belakang
Penentuan tingkat kematangan buah pasca-panen merupakan tahap krusial dalam sektor pertanian dan perkebunan, termasuk pada komoditas utama seperti **tomat**, **pisang**, dan **kelapa sawit**. Selama ini proses penyortiran kematangan masih banyak dilakukan secara manual mengandalkan pengamatan visual manusia. Metode manual memiliki keterbatasan berupa subjektivitas penilaian, kelelahan pekerja pada volume produksi besar, serta ketidakkonsistenan standar mutu yang dapat menurunkan nilai jual hasil panen.

Perkembangan teknologi *Computer Vision* dan *Machine Learning* menawarkan solusi otomatisasi klasifikasi kematangan buah berbasis citra digital secara cepat, objektif, dan konsisten. Namun, dalam praktiknya terdapat dua pendekatan utama yang sering dipertimbangkan: pendekatan **Machine Learning klasik berbasis ekstraksi fitur manual** (seperti **Random Forest** dengan fitur warna dan tekstur) yang ringan serta mudah diinterpretasikan, dan pendekatan **Deep Learning** (seperti **Convolutional Neural Network / CNN**) yang mampu mempelajari representasi fitur spasial secara otomatis dari piksel gambar. Oleh karena itu, proyek ini dilakukan untuk membangun sekaligus membandingkan kinerja **CNN (MobileNetV3-Small)** dan **Random Forest** dalam mengklasifikasikan tingkat kematangan buah tomat, pisang, dan kelapa sawit berdasarkan citra digital, serta mengintegrasikannya ke dalam dashboard web interaktif berbasis **Streamlit**.

## 1.2 Rumusan Masalah
1. Bagaimana merancang tahapan preprocessing citra dan ekstraksi fitur numerik (warna dan tekstur) yang optimal untuk mengklasifikasikan tingkat kematangan buah tomat, pisang, dan kelapa sawit?
2. Bagaimana perbandingan kinerja algoritma **CNN (MobileNetV3)** dan **Random Forest** berdasarkan metrik *Accuracy*, *Precision*, *Recall*, *F1-Score*, *Confusion Matrix*, dan *ROC-AUC*?
3. Fitur citra apa yang paling berpengaruh dalam menentukan tingkat kematangan buah, dan bagaimana karakteristik dataset memengaruhi selisih performa kedua algoritma?
4. Bagaimana mengimplementasikan model terlatih ke dalam aplikasi web dashboard lokal agar mudah diuji dan didemonstrasikan?

## 1.3 Tujuan Proyek
1. Membangun pipeline klasifikasi citra kematangan buah dengan total **3.000 data** (1.000 Tomat, 1.000 Pisang, 1.000 Kelapa Sawit), **6 tahapan preprocessing**, **17 fitur citra**, dan **8 visualisasi** EDA serta evaluasi.
2. Melatih dan mengevaluasi 3 pasangan model terpisah (**CNN vs Random Forest**) untuk masing-masing komoditas buah.
3. Memberikan analisis dan interpretasi mendalam mengenai alasan perbedaan kinerja kedua algoritma serta faktor data yang memengaruhinya.
4. Membangun aplikasi dashboard web berbasis **Streamlit** (localhost) untuk demonstrasi prediksi kematangan buah secara langsung.

## 1.4 Manfaat Proyek
Secara akademis, proyek ini memberikan pemahaman menyeluruh mengenai perbedaan perilaku *deep learning* dan *classical machine learning* pada kasus klasifikasi citra. Secara praktis, model ringan yang dihasilkan berpotensi menjadi dasar pengembangan sistem sortir otomatis pasca-panen pada industri pertanian dan perkebunan.

---

# BAB II  
# LANDASAN TEORI

## 2.1 Klasifikasi Citra Digital dalam Machine Learning
Klasifikasi citra (*image classification*) adalah tugas *supervised learning* untuk memetakan sebuah citra masukan ke salah satu kategori kelas yang telah ditentukan. Pada buah-buahan, indikator kematangan utamanya tercermin dari perubahan pigmen warna kulit serta perubahan tekstur permukaan (kehalusan, kerutan, bercak, atau kerusakan fisik).

## 2.2 Ekstraksi Fitur Warna (RGB, HSV) dan Tekstur (GLCM)
Agar citra digital dapat diproses oleh algoritma berbasis data tabular seperti Random Forest, dilakukan ekstraksi fitur numerik. Ruang warna **RGB** (*Red, Green, Blue*) merepresentasikan intensitas warna dasar, sedangkan ruang warna **HSV** (*Hue, Saturation, Value*) memisahkan rona warna (*Hue*) dan kejenuhan warna (*Saturation*) dari pencahayaan (*Value*) sehingga lebih stabil terhadap variasi cahaya. Untuk menangkap pola permukaan kulit buah, digunakan **GLCM** (*Gray-Level Co-occurrence Matrix*) yang menghitung statistik hubungan intensitas antar piksel bertetangga, yaitu *Contrast*, *Dissimilarity*, *Homogeneity*, *Energy*, dan *Correlation*.

## 2.3 Random Forest
**Random Forest** adalah algoritma *ensemble learning* berbasis metode *bagging* yang menggabungkan banyak pohon keputusan (*Decision Tree*) yang dilatih pada subset data dan fitur secara acak. Keputusan akhir klasifikasi ditentukan berdasarkan suara terbanyak (*majority voting*) atau rata-rata probabilitas seluruh pohon. Keunggulan Random Forest antara lain tahan terhadap *overfitting* pada data tabular, cepat dilatih tanpa GPU, serta menyediakan nilai **Feature Importance** untuk interpretasi fitur.

## 2.4 Convolutional Neural Network (CNN) & Transfer Learning MobileNetV3
**CNN** adalah arsitektur *deep learning* yang menggunakan lapisan konvolusi untuk mengekstrak fitur spasial bertingkat (tepi, tekstur, bercak, hingga bentuk objek) langsung dari matriks piksel gambar. Pada proyek ini digunakan **Transfer Learning** dengan arsitektur **MobileNetV3-Small** yang telah dilatih sebelumnya pada dataset ImageNet. Pemilihan MobileNetV3-Small bertujuan agar model mencapai akurasi tinggi dan konvergensi cepat pada dataset berukuran 1.000 gambar per buah, sekaligus memiliki ukuran file yang sangat ringan (~6,2 MB) untuk dijalankan pada aplikasi web.

## 2.5 Metrik Evaluasi Klasifikasi
Evaluasi kinerja model klasifikasi multi-kelas menggunakan:
- **Accuracy:** Proporsi prediksi yang benar terhadap seluruh data uji.
- **Precision (Macro):** Rata-rata ketepatan prediksi positif pada setiap kelas.
- **Recall (Macro):** Rata-rata kemampuan model menemukan kembali seluruh sampel aktual pada setiap kelas.
- **F1-Score (Macro):** Rata-rata harmonik antara *Precision* dan *Recall*.
- **Confusion Matrix:** Matriks yang memetakan prediksi model terhadap label aktual untuk melihat pola kesalahan antar kelas.
- **ROC-AUC (One-vs-Rest Macro):** Mengukur kemampuan model membedakan probabilitas antar kelas secara keseluruhan (semakin mendekati 1,0 semakin baik).

---

# BAB III  
# METODOLOGI

## 3.1 Alur Kerja Proyek
Proyek ini dijalankan secara bertahap mengikuti alur: **Identifikasi Masalah → Pengumpulan Dataset Kaggle → 6 Tahap Preprocessing → Ekstraksi 17 Fitur → EDA & Visualisasi (1–4) → Pemodelan CNN vs Random Forest → Evaluasi & Visualisasi (5–8) → Implementasi Dashboard Web Streamlit**. Proses pelatihan model dilakukan menggunakan **Google Colab (GPU T4)**, sedangkan demonstrasi web dijalankan secara lokal menggunakan **Streamlit**.

## 3.2 Pengumpulan Dataset
Dataset bersumber dari tiga repositori publik **Kaggle** dengan total **3.000 gambar** (masing-masing buah tepat **1.000 gambar** hasil *balanced round-robin sampling*):
1. **Tomat (`enalis/tomatoes-dataset`):** 1.000 gambar, 4 kelas (*Mentah*, *Matang*, *Terlalu Matang*, *Rusak / Busuk*).
2. **Pisang (`iamchaarles/banalyzer-banana-ripeness-classification-dataset`):** 1.000 gambar, 4 kelas (*Mentah*, *Matang*, *Terlalu Matang*, *Busuk*).
3. **Kelapa Sawit (`ramadanizikri112/ripeness-of-oil-palm-fruit`):** 1.000 gambar, 3 kelas (*Mentah*, *Matang*, *Terlalu Matang*).

## 3.3 Tahapan Preprocessing Data (6 Tahapan)
1. **Data Cleaning & Validasi Citra:** Memindai seluruh file, memfilter ekstensi gambar valid, membuang citra korup yang gagal dibuka, serta memetakan nama folder asli Kaggle ke label Bahasa Indonesia yang seragam.
2. **Resizing:** Menyeragamkan seluruh dimensi citra menjadi `224×224` piksel.
3. **Konversi Ruang Warna:** Mengonversi citra ke `RGB`, `HSV`, dan `Grayscale` (kuantisasi 32 level untuk GLCM).
4. **Normalisasi:** Menskalakan nilai piksel ke rentang `[0, 1]` untuk ekstraksi fitur serta normalisasi mean/std ImageNet (`mean=[0.485, 0.456, 0.406]`, `std=[0.229, 0.224, 0.225]`) untuk input CNN MobileNetV3.
5. **Data Augmentation:** Menerapkan `RandomHorizontalFlip`, `RandomRotation(15°)`, dan `ColorJitter` pada data latih CNN guna meningkatkan generalisasi model.
6. **Label Encoding & Stratified Split:** Mengubah label kelas menjadi kode numerik dan membagi data secara proporsional menjadi **70% Train (700 gambar)**, **15% Validation (150 gambar)**, dan **15% Test (150 gambar)** per buah. Indeks pembagian data yang sama persis dipakai untuk CNN dan Random Forest agar perbandingan berlangsung adil.

## 3.4 Ekstraksi 17 Fitur Citra
Setiap citra diekstrak melalui modul `src/feature_extraction.py` menjadi **17 fitur numerik**:
- **6 Fitur Warna RGB:** `r_mean`, `g_mean`, `b_mean`, `r_std`, `g_std`, `b_std`.
- **6 Fitur Warna HSV:** `h_mean`, `s_mean`, `v_mean`, `h_std`, `s_std`, `v_std`.
- **5 Fitur Tekstur GLCM (rata-rata 4 sudut: 0°, 45°, 90°, 135°):** `glcm_contrast`, `glcm_dissimilarity`, `glcm_homogeneity`, `glcm_energy`, `glcm_correlation`.

## 3.5 Konfigurasi Pemodelan
- **Random Forest:** `RandomForestClassifier(n_estimators=200, random_state=42)`, dilatih pada 17 fitur hasil ekstraksi untuk masing-masing buah.
- **CNN (MobileNetV3-Small):** Pretrained ImageNet, lapisan classifier akhir diubah sesuai jumlah kelas, optimizer `AdamW` (`lr=1e-4`), `CrossEntropyLoss`, `batch_size=32`, `epochs=15`, menyimpan bobot terbaik berdasarkan *Validation Accuracy*.

---

# BAB IV  
# HASIL DAN PEMBAHASAN

## 4.1 Exploratory Data Analysis (EDA) & Visualisasi 1–4
Berdasarkan hasil eksplorasi data terhadap 3.000 gambar, seluruh kelas pada masing-masing buah telah terdistribusi secara seimbang (250 gambar/kelas untuk Tomat dan Pisang; 333–334 gambar/kelas untuk Kelapa Sawit).

- **Visualisasi 1 — Distribusi Kelas:** ![Distribusi Kelas](outputs/plots/01_distribusi_kelas.png)
- **Visualisasi 2 — Sampel Citra Representatif:** ![Sampel Citra](outputs/plots/02_sampel_citra.png)
- **Visualisasi 3 — Distribusi Fitur Warna (Hue Mean):** ![Distribusi Fitur Warna](outputs/plots/03_distribusi_fitur_warna.png)
- **Visualisasi 4 — Correlation Heatmap 17 Fitur:** ![Correlation Heatmap](outputs/plots/04_correlation_heatmap.png)

Dari boxplot fitur warna terlihat adanya pergeseran nilai *Hue* antar tingkat kematangan (misalnya tomat mentah yang hijau bergeser ke merah saat matang), namun masih terdapat irisan rentang warna antara kelas *Terlalu Matang* dan *Rusak / Busuk*. Dari *correlation heatmap*, fitur intensitas RGB dan *Value* (V) memiliki korelasi positif kuat, sementara fitur tekstur GLCM (`contrast`, `dissimilarity`, `homogeneity`) memberikan dimensi informasi baru yang melengkapi fitur warna.

## 4.2 Hasil Evaluasi dan Perbandingan Kinerja Model
Pengujian pada **Test Set (150 gambar uji per buah / 450 gambar uji total)** menghasilkan perbandingan performa sebagai berikut:

| Buah | Algoritma | Accuracy | Precision | Recall | F1-Score | ROC-AUC |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Tomat** (1.000) | **CNN (MobileNetV3)** | **94,67%** | **94,67%** | **94,67%** | **94,67%** | **99,67%** |
| **Tomat** (1.000) | Random Forest (17 Fitur) | 79,33% | 80,04% | 79,39% | 79,16% | 95,25% |
| **Pisang** (1.000) | **CNN (MobileNetV3)** | **93,33%** | **93,63%** | **93,33%** | **93,35%** | **99,64%** |
| **Pisang** (1.000) | Random Forest (17 Fitur) | 90,00% | 90,08% | 89,99% | 89,88% | 98,21% |
| **Kelapa Sawit** (1.000) | **CNN (MobileNetV3)** | **92,67%** | **92,67%** | **92,67%** | **92,65%** | **97,99%** |
| **Kelapa Sawit** (1.000) | Random Forest (17 Fitur) | 82,00% | 81,93% | 82,00% | 81,85% | 92,65% |

- **Visualisasi 5 — Learning Curves CNN:** ![Learning Curves CNN](outputs/plots/05_cnn_learning_curves.png)
- **Visualisasi 6 — Confusion Matrix Perbandingan:** ![Confusion Matrix](outputs/plots/06_confusion_matrix_comparison.png)
- **Visualisasi 7 — Grafik Perbandingan Metrik:** ![Perbandingan Metrik](outputs/plots/07_perbandingan_metrik.png)
- **Visualisasi 8 — Feature Importance Random Forest:** ![Feature Importance](outputs/plots/08_rf_feature_importance.png)

## 4.3 Analisis & Interpretasi Mendalam
1. **Keunggulan Konsisten CNN (MobileNetV3):**  
   Pada ketiga jenis buah, CNN unggul dengan selisih akurasi **+15,34%** pada Tomat, **+3,33%** pada Pisang, dan **+10,67%** pada Kelapa Sawit, serta *ROC-AUC* sangat tinggi (97,99%–99,67%). Kurva *training* dan *validation* menunjukkan konvergensi yang stabil tanpa *overfitting* parah berkat *transfer learning* dan augmentasi data.
2. **Pengaruh Karakteristik Data terhadap Kinerja Random Forest:**  
   - **Kasus Pisang (Random Forest 90,00%):** Selisih antara Random Forest dan CNN paling tipis (hanya 3,33%). Hal ini disebabkan perubahan kematangan pisang sangat konsisten pada warna kulit secara menyeluruh (hijau → kuning cerah → cokelat berbintik → hitam), sehingga fitur saturasi HSV (`s_mean` = 0,114 dan `s_std` = 0,110) menjadi pembeda utama yang sangat efektif.
   - **Kasus Tomat (Random Forest 79,33% vs CNN 94,67%):** Pada *Confusion Matrix* Random Forest, kesalahan terbesar terjadi ketika **11 citra kelas *Rusak / Busuk* salah diprediksi sebagai *Terlalu Matang***. Penyebabnya adalah kedua kelas sama-sama didominasi warna merah gelap/kusam secara rata-rata global; pembeda utamanya adalah bercak luka, kerutan, atau pembusukan lokal yang dapat dikenali CNN melalui filter spasial, tetapi hilang saat diringkas menjadi nilai rata-rata global pada Random Forest.
   - **Kasus Kelapa Sawit (Random Forest 82,00% vs CNN 92,67%):** Tandan buah sawit memiliki latar belakang dan pencahayaan luar ruang (*outdoor*) yang beragam, serta kombinasi buah hitam-oranye dalam satu tandan. Fitur `h_std` (0,105), `s_std` (0,091), dan `glcm_contrast` (0,077) menjadi kontributor terbesar Random Forest, namun tetap lebih rentan salah antara *Matang* dan *Terlalu Matang* dibanding CNN.
3. **Implikasi Praktis:**  
   Dengan ukuran bobot model hanya sekitar **6,2 MB** per buah, **CNN MobileNetV3-Small** memberikan keseimbangan terbaik antara akurasi tinggi (>92%) dan efisiensi komputasi, sehingga sangat sesuai untuk diintegrasikan pada sistem sortir pasca-panen. Sementara itu, **Random Forest** bernilai tinggi sebagai model pembanding (*baseline*) dan alat interpretasi untuk membuktikan bahwa variasi warna ruang HSV merupakan indikator paling dominan dalam penentuan kematangan buah.

## 4.4 Implementasi Dashboard Web (Streamlit)
Seluruh 6 model terlatih dan 8 visualisasi telah diintegrasikan ke dalam aplikasi web `app.py` menggunakan **Streamlit** yang berjalan di `http://localhost:8501`. Pengguna dapat memilih jenis buah (Tomat, Pisang, atau Kelapa Sawit), mengunggah foto buah, lalu melihat hasil prediksi dan grafik probabilitas **CNN** vs **Random Forest** secara berdampingan beserta nilai 17 fitur citra yang diekstrak secara *real-time*.

---

# BAB V  
# KESIMPULAN DAN SARAN

## 5.1 Kesimpulan
1. Sistem klasifikasi kematangan buah berbasis citra digital berhasil dibangun menggunakan **3.000 gambar** (1.000 Tomat, 1.000 Pisang, 1.000 Kelapa Sawit), **6 tahapan preprocessing**, **17 fitur citra (RGB, HSV, GLCM)**, dan **8 visualisasi** EDA serta evaluasi.
2. **CNN (MobileNetV3-Small)** terbukti lebih unggul dibandingkan **Random Forest** pada seluruh komoditas buah, dengan akurasi **94,67%** (Tomat), **93,33%** (Pisang), dan **92,67%** (Kelapa Sawit), dibandingkan Random Forest sebesar **79,33%** (Tomat), **90,00%** (Pisang), dan **82,00%** (Kelapa Sawit).
3. Fitur warna ruang **HSV** (`h_mean`, `h_std`, `s_mean`, `s_std`) dan tekstur **GLCM** (`glcm_contrast`, `glcm_dissimilarity`) merupakan fitur paling berpengaruh bagi Random Forest, namun tetap memiliki keterbatasan dalam membedakan cacat fisik lokal dibandingkan ekstraksi fitur spasial otomatis milik CNN.
4. Aplikasi dashboard web berbasis **Streamlit** berhasil dibuat dan dapat menjalankan inferensi kedua model secara langsung pada localhost.

## 5.2 Saran
1. Menambahkan tahap segmentasi latar belakang (*background removal*) sebelum ekstraksi fitur warna agar performa Random Forest pada citra *outdoor* (seperti Kelapa Sawit) meningkat.
2. Menambahkan teknik *Explainable AI* seperti **Grad-CAM** pada CNN agar area buah yang menjadi fokus keputusan model dapat divisualisasikan langsung di dashboard.
3. Menguji *hyperparameter tuning* (seperti *GridSearchCV* pada Random Forest dan *learning rate scheduler* pada CNN) serta menambah kelas *Setengah Matang* khusus untuk komoditas Tomat dan Pisang menggunakan dataset lapangan.

---

# LAMPIRAN

1. **Dataset:**
   - Tomat: `https://www.kaggle.com/datasets/enalis/tomatoes-dataset`
   - Pisang: `https://www.kaggle.com/datasets/iamchaarles/banalyzer-banana-ripeness-classification-dataset`
   - Kelapa Sawit: `https://www.kaggle.com/datasets/ramadanizikri112/ripeness-of-oil-palm-fruit`
2. **Source Code & Repositori:**
   - Notebook Training & EDA: `notebooks/training_colab.ipynb`
   - Modul Ekstraksi 17 Fitur: `src/feature_extraction.py`
   - Aplikasi Web Streamlit: `app.py`
   - Ringkasan Metrik Evaluasi: `outputs/metrics/summary_metrics.json`
3. **Dokumentasi Visualisasi:** Tersedia lengkap pada folder `outputs/plots/` (`01_distribusi_kelas.png` hingga `08_rf_feature_importance.png`).
