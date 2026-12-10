from pathlib import Path

import pandas as pd


FOLDER_PROYEK = Path(__file__).resolve().parents[1]
FILE_DATASET = FOLDER_PROYEK / "data" / "raw" / "mtcars.csv"
FILE_HASIL = FOLDER_PROYEK / "data" / "processed" / "dataset_mobil_saw.csv"


def main() -> None:
    """Menyiapkan data alternatif dan mengonversi satuan kriteria SAW."""
    data = pd.read_csv(FILE_DATASET)
    kolom_nama = next(
        (nama for nama in ("model", "Unnamed: 0", "rownames") if nama in data.columns),
        None,
    )
    if kolom_nama is None:
        raise ValueError("Kolom nama mobil tidak ditemukan.")

    kolom_wajib = [kolom_nama, "mpg", "hp", "wt"]
    kolom_tidak_ada = [kolom for kolom in kolom_wajib if kolom not in data.columns]
    if kolom_tidak_ada:
        raise ValueError(f"Kolom dataset tidak lengkap: {kolom_tidak_ada}")

    hasil = data[kolom_wajib].copy().rename(columns={kolom_nama: "nama_mobil"})
    hasil.insert(0, "id", [f"A{i}" for i in range(1, len(hasil) + 1)])
    hasil["efisiensi_km_l"] = hasil.pop("mpg") * 0.425143707
    hasil["tenaga_hp"] = hasil.pop("hp")
    hasil["berat_kg"] = hasil.pop("wt") * 453.59237
    hasil = hasil[["id", "nama_mobil", "efisiensi_km_l", "tenaga_hp", "berat_kg"]]

    FILE_HASIL.parent.mkdir(parents=True, exist_ok=True)
    hasil.to_csv(FILE_HASIL, index=False)
    print(f"Dataset olahan tersimpan: {FILE_HASIL}")
    print(hasil.head().to_string(index=False))


if __name__ == "__main__":
    main()
