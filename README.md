# Web Model ML Pendidikan

Aplikasi web lokal untuk melatih model Linear Regression dan memprediksi `Exam_Score`.

## 1. Siapkan dataset
Unduh CSV dari:
https://www.kaggle.com/datasets/lainguyn123/student-performance-factors

Simpan di komputer Anda. Aplikasi meminta CSV melalui uploader lokal Streamlit. Gunakan dataset publik/sintetis, jangan gunakan data identitas atau dokumen sensitif siswa.

## 2. Jalankan di komputer sendiri
Pastikan Python 3.10 atau lebih baru sudah terpasang. Buka terminal pada folder ini, lalu jalankan:

```bash
python -m venv .venv
```

Aktifkan environment:
- Windows: `.venv\Scripts\activate`
- macOS/Linux: `source .venv/bin/activate`

Install pustaka:
```bash
pip install -r requirements.txt
```

Jalankan aplikasi:
```bash
streamlit run app.py
```

Aplikasi akan terbuka di browser pada alamat lokal, biasanya `http://localhost:8501`.

## 3. Fitur
- Membaca dan memeriksa CSV.
- Menghapus duplikat dan baris target kosong.
- Mengisi missing values dengan median/modus.
- One-Hot Encoding untuk fitur kategorikal.
- Training/testing split yang dapat diatur (default 80:20).
- Linear Regression.
- Evaluasi MAE, RMSE, dan R².
- Prediksi nilai dari input baru.
- Unduh hasil prediksi testing sebagai CSV.

## 4. Fitur model
Target: `Exam_Score`.
Prediktor: jam belajar, kehadiran, nilai sebelumnya, tidur, bimbingan belajar, aktivitas fisik, keterlibatan orang tua, akses sumber belajar, kegiatan ekstrakurikuler, motivasi, akses internet, kualitas guru, tipe sekolah, dan pengaruh teman.

## 5. Privasi
Aplikasi ini dirancang untuk berjalan di komputer lokal. Jangan deploy dataset siswa atau data sensitif ke hosting publik. Jika akan dipublikasikan, gunakan dataset publik/sintetis saja dan lakukan pemeriksaan keamanan serta lisensi.
