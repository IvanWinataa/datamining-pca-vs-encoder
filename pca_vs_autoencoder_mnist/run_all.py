import os
import sys
import time
import nbformat
from nbconvert.preprocessors import ExecutePreprocessor, CellExecutionError

def run_notebook(notebook_path):
    print(f"============================================================")
    print(f"Menjalankan: {os.path.basename(notebook_path)}")
    print(f"============================================================")
    
    start_time = time.time()
    
    # Baca notebook
    with open(notebook_path, 'r', encoding='utf-8') as f:
        nb = nbformat.read(f, as_version=4)
    
    # Gunakan folder notebook sebagai working directory saat eksekusi
    notebook_dir = os.path.dirname(os.path.abspath(notebook_path))
    
    # Inisialisasi execute preprocessor
    # timeout=None berarti tidak ada batas waktu (berguna untuk training AutoEncoder/t-SNE)
    ep = ExecutePreprocessor(timeout=None, kernel_name='python3')
    
    try:
        ep.preprocess(nb, {'metadata': {'path': notebook_dir}})
        # Simpan kembali notebook yang sudah dieksekusi
        with open(notebook_path, 'w', encoding='utf-8') as f:
            nbformat.write(nb, f)
        elapsed = time.time() - start_time
        print(f"SELESAI: {os.path.basename(notebook_path)} dalam {elapsed:.2f} detik\n")
        return True
    except CellExecutionError as e:
        print(f"ERROR saat mengeksekusi {os.path.basename(notebook_path)}:")
        print(e)
        return False

def main():
    base_dir = os.path.dirname(os.path.abspath(__file__))
    eksperimen_dir = os.path.join(base_dir, 'eksperimen')
    
    notebooks = [
        '01_unduh_data.ipynb',
        '02_persiapan_data.ipynb',
        '03_analisis_awal.ipynb',
        '04_pca.ipynb',
        '05_autoencoder_2layer.ipynb',
        '06_autoencoder_3layer.ipynb',
        '07_visualisasi_tsne.ipynb',
        '08_perbandingan_hasil.ipynb',
        '09_kesimpulan.ipynb'
    ]
    
    total_start = time.time()
    success_count = 0
    
    for nb_name in notebooks:
        nb_path = os.path.join(eksperimen_dir, nb_name)
        if not os.path.exists(nb_path):
            print(f"File tidak ditemukan: {nb_path}")
            continue
            
        success = run_notebook(nb_path)
        if not success:
            print("Eksekusi dihentikan karena terjadi kesalahan.")
            sys.exit(1)
        success_count += 1
            
    total_elapsed = time.time() - total_start
    print(f"============================================================")
    print(f"Semua {success_count} notebook berhasil dijalankan!")
    print(f"Total waktu eksekusi: {total_elapsed/60:.2f} menit")
    print(f"============================================================")

if __name__ == '__main__':
    main()
