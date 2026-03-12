# Proyek Analisis Sentimen: Ulasan Aplikasi Play Store

## Deskripsi Proyek

Proyek ini bertujuan untuk membangun model _Machine Learning_ / _Deep Learning_ yang mampu mengklasifikasikan sentimen ulasan pengguna aplikasi di Google Play Store ke dalam tiga kelas: **Positif, Netral, dan Negatif**.

Proyek ini dibangun dari nol (_scratch_), mulai dari tahap pengumpulan data (_scraping_) mandiri, prapemrosesan teks, ekstraksi fitur, hingga pelatihan model _Deep Learning_ menggunakan arsitektur Bidirectional LSTM (Bi-LSTM).

## Tujuan Utama (Key Objectives)

1. **Scraping Mandiri:** Mengumpulkan minimal 10.000 sampel ulasan berbahasa Indonesia dari Google Play Store.
    
2. **Arsitektur Deep Learning:** Menggunakan TensorFlow/Keras dengan arsitektur Bi-LSTM (atau variasi 1D CNN + LSTM) untuk pemrosesan teks sekuensial.
    
3. **High Accuracy Target:** Mencapai akurasi di atas **92%** pada _Training Set_ DAN _Testing Set_.
    
4. **Multiclass Classification:** Menghasilkan prediksi untuk 3 kelas sentimen (Positif, Netral, Negatif).
    

## Project Structure

The project is organized as follows:
- `data/`: Contains raw and processed datasets.
- `models/`: Stores trained model files (e.g., `.h5`).
- `outputs/`: Stores visualization plots and results.
- `src/`: Source code directory containing:
    - `scraper_play_store.py`: CLI script to scrape reviews from Google Play Store, deduplicate them, label them, and create final balanced datasets.
    - `analisis_sentimen_BiLSTM.py`: CLI script for preprocessing, running 3 training schemes, evaluation, artifact export, and inference demo.
    - `resources/`: Indonesian slang normalization map, stopword list, and heuristic label refinement rules.
- `notebooks/`: Directory for Jupyter notebooks.
- `requirements.txt`: List of required Python libraries.

## How to Setup

1. Create a virtual environment:
   ```bash
   python -m venv .venv
   source .venv/bin/activate  # On Windows use `.venv\Scripts\activate`
   ```
2. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```

## Usage

1. **Scraping Data**
   ```bash
   python src/scraper_play_store.py \
     --app-id com.tokopedia.tkpd \
     --raw-target 30000 \
     --final-target 10000 \
     --output tokopedia_full
   ```
   Hasil scraping mentah disimpan ke `data/raw/`, dataset dedup penuh ke `data/processed/*_dedup_full.csv`, dataset final hasil sampling ke `data/processed/*_final.csv`, dan ringkasan distribusi label ke `outputs/`.
   Review bintang 3 akan dirapikan lagi dengan heuristic label refinement berbasis teks sehingga kolom output memuat:
   - `label_rating`: label dasar dari rating bintang
   - `label`: label final setelah refinement
   - `refine_reason`, `refine_positive_score`, `refine_negative_score`, `refine_neutral_score`

2. **Training Model**
   ```bash
   python src/analisis_sentimen_BiLSTM.py
   ```
   Tanpa `--data-path`, script akan otomatis memilih dataset terbaru di `data/processed/` dengan prioritas `*_dedup_full.csv`, lalu fallback ke `*_final.csv`.

   Jika ingin memaksa dataset tertentu:
   ```bash
   python src/analisis_sentimen_BiLSTM.py \
     --data-path data/processed/tokopedia_full_dedup_full.csv \
     --experiment all
   ```
   Script training akan menjalankan 3 eksperimen:
   - `exp1_bilstm_80_20`
   - `exp2_bilstm_70_30`
   - `exp3_cnn_bilstm_80_20`

3. **Artefak Output**
   - Model terbaik: `models/sentiment_model_best.keras`
   - Tokenizer: `models/tokenizer_best.pkl`
   - Label encoder: `models/label_encoder_best.pkl`
   - Ringkasan metrik eksperimen: `outputs/metrics_ringkasan_eksperimen.csv`
   - Plot history dan classification report tiap eksperimen: `outputs/experiments/`
    

## Catatan untuk Developer / Pengelola

Proyek ini berfokus murni pada optimasi _pipeline machine learning_. Urusan _packaging_ akhir (seperti konversi ke `.ipynb`, pembuatan `requirements.txt`, dan struktur folder submission) akan ditangani secara manual oleh pemilik proyek. Fokus utama _codebase_ ini adalah **ekstraksi data yang bersih dan pencapaian metrik akurasi >92% tanpa** _**overfitting**_.
