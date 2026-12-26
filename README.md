# Analisis Sentimen Ulasan Produk Amazon Skala Besar (PySpark & Logistic Regression)

Notebook: `amazon_review_sentiment_pyspark.ipynb`

## Masalah & Metode
Menggabungkan **8.300.049 ulasan pelanggan Amazon** dari tiga kategori (`Toys`: 4.864.249, `Electronics`: 3.093.869, `Software`: 341.931) ke dalam satu Spark DataFrame agar pembersihan teks dan pemodelan tetap berjalan tanpa membebani memori satu mesin.

Eksperimen terdiri dari dua tahap:
1. **Agregasi sentimen per kategori (sampel 30%):** tokenisasi terdistribusi untuk membandingkan proporsi keluhan negatif antar kategori produk.
2. **Klasifikasi sentimen Spark ML (sampel 10%, 764.697 ulasan berlabel):** ulasan bintang 4–5 diberi label Positif (`637.869`) dan bintang 1–2 Negatif (`126.828`), lalu dilatih memakai pipeline `Tokenizer` -> `StopWordsRemover` -> `HashingTF(numFeatures=10000)` -> `IDF` -> `LogisticRegression(maxIter=10, regParam=0.01)` dengan split 80/20.

## Hasil Utama
- **Test ROC-AUC:** **0,9346** (`93,46%`) pada data uji berlabel (~153 ribu ulasan).
- **Temuan bisnis antar kategori (sampel 30%):** kategori **Software** mencatat proporsi kata sentimen negatif paling tinggi (**17,65%**; 14.229 negatif vs 66.398 positif), lebih dari dua kali lipat **Electronics** (**8,35%**) dan **Toys** (**7,12%**).

## Catatan Keterbatasan
Label didominasi kelas positif (83,41% vs 16,59%) dan pipeline linear atas `HashingTF` belum menangkap kalimat negasi bertingkat atau sarkasme. Penambahan bobot kelas (`weightCol`) serta evaluasi F1 kelas minoritas cocok untuk iterasi berikutnya.
