from pathlib import Path

import numpy as np
import pandas as pd


FOLDER_PROYEK = Path(__file__).resolve().parents[1]
FILE_DATASET = FOLDER_PROYEK / "data" / "raw" / "mtcars.csv"
FILE_DATASET_PROSES = (
    FOLDER_PROYEK / "data" / "processed" / "dataset_mobil_saw.csv"
)


def main() -> None:
    """Memeriksa kelengkapan data dan hasil konversi satuan."""
    data_asli = pd.read_csv(FILE_DATASET)
    data_proses = pd.read_csv(FILE_DATASET_PROSES)
    kolom_nama = next(
        (nama for nama in ("model", "Unnamed: 0", "rownames") if nama in data_asli.columns),
        None,
    )
    if kolom_nama is None:
        raise ValueError("Kolom nama mobil tidak ditemukan.")

    assert len(data_proses) == len(data_asli) == 32
    assert data_proses["nama_mobil"].tolist() == data_asli[kolom_nama].tolist()
    assert data_proses.isna().sum().sum() == 0
    assert data_proses["nama_mobil"].is_unique
    assert np.allclose(
        data_proses["efisiensi_km_l"], data_asli["mpg"] * 0.425143707
    )
    assert np.allclose(data_proses["tenaga_hp"], data_asli["hp"])
    assert np.allclose(
        data_proses["berat_kg"], data_asli["wt"] * 453.59237
    )

    print("Validasi dataset berhasil.")
    print(f"Jumlah alternatif: {len(data_proses)}")
    print(data_proses.head().to_string(index=False))


if __name__ == "__main__":
    main()
