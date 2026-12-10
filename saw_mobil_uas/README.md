# Pemeringkatan Mobil dengan Metode SAW

Proyek UAS Pemodelan dan Simulasi untuk menerapkan Simple Additive Weighting
pada dataset `mtcars`.

## Struktur

- `app_saw.py` — antarmuka Streamlit.
- `saw.py` — fungsi inti pemuatan data, konversi, normalisasi, preferensi, dan ranking.
- `data/raw/mtcars.csv` — dataset sumber.
- `data/processed/dataset_mobil_saw.csv` — hasil persiapan data.
- `scripts/siapkan_dataset.py` — membuat dataset olahan.
- `scripts/validasi_dataset.py` — memvalidasi data dan konversi.
- `output/` — hasil perhitungan CSV dan grafik.
- `.streamlit/config.toml` — tema aplikasi.

## Menjalankan aplikasi

Jalankan perintah dari folder proyek:

```powershell
python -m pip install -r requirements.txt
python -m streamlit run app_saw.py
```

## Menyiapkan dan memvalidasi data

```powershell
python scripts/siapkan_dataset.py
python scripts/validasi_dataset.py
python saw.py
```
