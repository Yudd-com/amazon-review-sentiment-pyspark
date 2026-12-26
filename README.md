# Analisis Sentimen 8,3 Juta Ulasan Produk Amazon (PySpark & Logistic Regression)

Notebook: `amazon_review_sentiment_pyspark.ipynb`

## Masalah Bisnis & Pendekatan
Membaca jutaan ulasan pelanggan secara manual tidak mungkin dilakukan tim produk. Proyek ini menggabungkan **8.300.049 ulasan Amazon** dari tiga kategori (`Toys`: 4.864.249, `Electronics`: 3.093.869, `Software`: 341.931) di Apache PySpark agar pemetaan keluhan antar kategori dan pemilahan sentimen otomatis berjalan mulus tanpa batas memori satu komputer.

Dua tahap dijalankan di Spark:
1. **Pemetaan keluhan per kategori (sampel 30%):** membandingkan proporsi kata positif dan negatif untuk melihat lini produk mana yang paling banyak dikeluhkan.
2. **Pemilah sentimen otomatis (sampel 10%, 764.697 ulasan berlabel):** rating 4–5 diberi label Positif (`637.869`) dan rating 1–2 Negatif (`126.828`), lalu dilatih dengan `Tokenizer` -> `StopWordsRemover` -> `HashingTF(numFeatures=10000)` -> `IDF` -> `LogisticRegression(maxIter=10, regParam=0.01)` pada split 80/20.

## Hasil Utama
- **Kategori paling bermasalah:** **Software** mencatat proporsi keluhan negatif **17,65%** (14.229 negatif vs 66.398 positif), lebih dari dua kali lipat **Electronics (8,35%)** dan **Toys (7,12%)**. Tim produk dapat memprioritaskan perbaikan kualitas dan panduan pengguna di kategori ini lebih dulu.
- **Akurasi pemilah otomatis:** **Test ROC-AUC 93,46% (`0,9346`)** pada ~153 ribu ulasan uji.

## Catatan Keterbatasan
Data latih didominasi ulasan positif (83,41% vs 16,59%) dan pendekatan berbasis frekuensi kata belum menangkap sarkasme atau negasi panjang. Penambahan bobot kelas (`weightCol`) serta pantauan Recall kelas negatif disarankan sebelum dipakai untuk sistem peringatan keluhan harian.
