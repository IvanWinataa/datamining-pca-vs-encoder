# PCA vs AutoEncoder — Reduksi Dimensi dan Visualisasi MNIST

## 📌 Deskripsi Proyek

Proyek ini membandingkan dua metode reduksi dimensi pada dataset MNIST:

1. **PCA (Principal Component Analysis)** — metode linear klasik
2. **AutoEncoder** — metode non-linear berbasis deep learning

Fokus penelitian:
- Membandingkan kualitas representasi fitur hasil PCA dan AutoEncoder melalui visualisasi **t-SNE**
- Membandingkan performa AutoEncoder dengan variasi arsitektur encoder **2 layer** dan **3 layer**

## 📁 Struktur Folder

```
pca_vs_autoencoder_mnist/
├── dataset/
│   ├── raw/              # Data mentah MNIST
│   └── clean/            # Data setelah preprocessing
├── hasil/
│   ├── grafik/           # Semua visualisasi
│   ├── model_tersimpan/  # Model PCA & AutoEncoder
│   └── metrik/           # Hasil evaluasi (CSV)
├── eksperimen/
│   ├── 01_unduh_data.ipynb
│   ├── 02_persiapan_data.ipynb
│   ├── 03_analisis_awal.ipynb
│   ├── 04_pca.ipynb
│   ├── 05_autoencoder_2layer.ipynb
│   ├── 06_autoencoder_3layer.ipynb
│   ├── 07_visualisasi_tsne.ipynb
│   ├── 08_perbandingan_hasil.ipynb
│   └── 09_kesimpulan.ipynb
├── requirements.txt
└── README.md
```

## 🔬 Konfigurasi Model

| Parameter | PCA | AE 2 Layer | AE 3 Layer |
|---|---|---|---|
| Arsitektur Encoder | — | 784→128→32 | 784→256→128→32 |
| Arsitektur Decoder | — | 32→128→784 | 32→128→256→784 |
| Latent Dimension | 32 | 32 | 32 |
| Aktivasi | — | ReLU | ReLU |
| Output | — | Sigmoid | Sigmoid |
| Loss | — | MSELoss | MSELoss |
| Optimizer | — | Adam (lr=0.001) | Adam (lr=0.001) |
| Epoch | — | 30 | 30 |
| Batch Size | — | 128 | 128 |

## 💻 Spesifikasi Hardware Target

- **GPU**: NVIDIA RTX 3050 Laptop GPU
- **RAM**: 16 GB
- **CPU**: Intel Core i5-11400H

## ⚙️ Instalasi

```bash
pip install -r requirements.txt
```

## 🚀 Cara Menjalankan

Jalankan notebook secara berurutan dari `01_unduh_data.ipynb` hingga `09_kesimpulan.ipynb`.

```bash
cd eksperimen
jupyter notebook
```

## 📊 Evaluasi

Metrik yang dihitung dan dibandingkan:
1. **Reconstruction Loss** (MSE)
2. **Training Time** (detik)
3. **Compression Ratio**
4. **Dimensi Awal vs Dimensi Hasil**
5. **Kualitas Visualisasi t-SNE**

## 🌱 Seed

Seluruh proses random menggunakan `SEED = 123` untuk reproducibility.
