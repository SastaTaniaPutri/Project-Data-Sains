# AgroBPNN — Aplikasi Klasifikasi Rekomendasi Jenis Tanaman

Aplikasi web Data Sains untuk merekomendasikan jenis tanaman berdasarkan 7 parameter unsur hara tanah dan kondisi iklim menggunakan metode **Backpropagation Neural Network (BPNN)**.

**Tugas Project 3 — Mata Kuliah Data Sains**  
Program Studi Teknik Informatika, Fakultas Teknik dan Teknologi Kemaritiman  
Universitas Maritim Raja Ali Haji Tanjungpinang (2026)

## Anggota Kelompok 2x3

| No | Nama | NIM |
| :---: | :--- | :--- |
| 1 | Salsa Nabilla | 2401020059 |
| 2 | Sasta Tania Putri | 2401020066 |
| 3 | Sheren Naomi B | 2401020077 |
| 4 | Vara Amelia | 2401020081 |
| 5 | M. Abthal Antasena | 2401020103 |
| 6 | M. Adriansyah | 2401020108 |

## Struktur Folder

- `data/Crop_recommendation.csv` — Dataset utama (*Crop Recommendation Dataset*, 2.200 baris, 7 fitur input numerik, 22 kelas tanaman seimbang).
- `train_bpnn.py` — Skrip *preprocessing*, pelatihan 3 skenario konfigurasi BPNN, evaluasi metrik, pembuatan 6 grafik otomatis, dan ekspor bundel model.
- `model/bpnn_bundle.pkl` — Bundel model BPNN terbaik (Model 1: `7 -> 16 -> 22`) bersama objek `StandardScaler` dan `LabelEncoder`.
- `app.py` — *Backend* server web lokal berbasis Flask dengan endpoint klasifikasi *real-time* `POST /predict`.
- `templates/index.html` — Antarmuka web interaktif dengan 4 tab navigasi (*Klasifikasi*, *Dataset & Referensi*, *EDA & Visualisasi*, dan *Model & Evaluasi*).
- `hasil_pengujian/` — Berkas `hasil_eksperimen.csv` dan 6 grafik evaluasi (`01_distribusi_kelas.png` sampai `06_confusion_matrix.png`).
- `requirements.txt` — Daftar pustaka Python yang diperlukan.

## Ringkasan Hasil Eksperimen BPNN

| Model | Hidden Layer | Learning Rate | Epoch / Batch | Accuracy | Precision (Macro) | Recall (Macro) | F1-Score (Macro) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1 (Terbaik)** | 1 Lapis (16) | 0,01 | 100 / 32 | **98,86%** | 98,89% | **98,86%** | **98,86%** |
| Model 2 | 2 Lapis (32–16) | 0,01 | 150 / 32 | 98,86% | 98,96% | 98,86% | 98,86% |
| Model 3 | 3 Lapis (64–32–16) | 0,005 | 200 / 32 | 97,95% | 98,14% | 97,95% | 97,95% |

## Cara Menjalankan di Komputer Lokal

1. Pastikan Python 3 sudah terinstal, lalu buka terminal di folder `Projekdatasains/`.
2. Instal seluruh pustaka yang diperlukan:
   ```bash
   pip install -r requirements.txt
   ```
3. *(Opsional)* Latih ulang 3 skenario model BPNN dan perbarui grafik evaluasi serta `model/bpnn_bundle.pkl`:
   ```bash
   python train_bpnn.py
   ```
4. Jalankan aplikasi web Flask:
   ```bash
   python app.py
   ```
5. Buka browser dan kunjungi `http://127.0.0.1:5000`.