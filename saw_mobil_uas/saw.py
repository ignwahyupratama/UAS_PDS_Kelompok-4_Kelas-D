from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


# ============================ KONFIGURASI ============================
FOLDER_PROGRAM = Path(__file__).resolve().parent
FOLDER_DATA = FOLDER_PROGRAM / "data"
FOLDER_OUTPUT = FOLDER_PROGRAM / "output"
FILE_DATASET = FOLDER_DATA / "raw" / "mtcars.csv"
FILE_HASIL = FOLDER_OUTPUT / "hasil_saw.csv"
FILE_GRAFIK = FOLDER_OUTPUT / "ranking_saw.png"

BOBOT_DEFAULT = np.array([0.50, 0.30, 0.20], dtype=float)
FAKTOR_MPG_KE_KM_L = 0.425143707
FAKTOR_WT_KE_KG = 453.59237


def load_data(file_dataset: Path = FILE_DATASET) -> pd.DataFrame:
    """Memuat data mobil dan memilih kolom yang digunakan metode SAW."""
    data = pd.read_csv(file_dataset)
    kolom_nama = next(
        (nama for nama in ("model", "Unnamed: 0", "rownames") if nama in data.columns),
        None,
    )
    if kolom_nama is None:
        raise ValueError(
            "Kolom nama mobil tidak ditemukan. Gunakan 'model', "
            "'Unnamed: 0', atau 'rownames'."
        )

    kolom_wajib = [kolom_nama, "mpg", "hp", "wt"]
    kolom_tidak_ada = [kolom for kolom in kolom_wajib if kolom not in data.columns]
    if kolom_tidak_ada:
        raise ValueError(f"Kolom dataset tidak lengkap: {kolom_tidak_ada}")

    data = data[kolom_wajib].copy()
    data = data.rename(columns={kolom_nama: "Nama"})
    data.insert(0, "ID", [f"A{i}" for i in range(1, len(data) + 1)])
    if data.empty:
        raise ValueError("Dataset tidak memiliki alternatif.")
    if data[["mpg", "hp", "wt"]].isna().any().any():
        raise ValueError("Kolom mpg, hp, dan wt tidak boleh berisi nilai kosong.")
    if not np.isfinite(data[["mpg", "hp", "wt"]].to_numpy(dtype=float)).all():
        raise ValueError("Kolom mpg, hp, dan wt harus berisi angka yang valid.")
    return data


def konversi(data: pd.DataFrame) -> pd.DataFrame:
    """Mengonversi mpg ke km/liter dan berat dari 1.000 lb ke kilogram."""
    kolom_wajib = {"ID", "Nama", "mpg", "hp", "wt"}
    if not kolom_wajib.issubset(data.columns):
        raise ValueError(f"Data harus memiliki kolom: {sorted(kolom_wajib)}")
    hasil = data[["ID", "Nama"]].copy()
    hasil["C1"] = data["mpg"] * FAKTOR_MPG_KE_KM_L
    hasil["C2"] = data["hp"]
    hasil["C3"] = data["wt"] * FAKTOR_WT_KE_KG
    return hasil


def bentuk_matriks_keputusan(data: pd.DataFrame) -> pd.DataFrame:
    """Membentuk matriks keputusan X berukuran jumlah alternatif x 3."""
    return data[["C1", "C2", "C3"]].astype(float)


def tentukan_nilai_acuan(
    data: pd.DataFrame, matriks: pd.DataFrame
) -> dict[str, tuple[float, str]]:
    """Menentukan nilai dan mobil acuan untuk setiap kriteria."""
    indeks_max_c1 = matriks["C1"].idxmax()
    indeks_max_c2 = matriks["C2"].idxmax()
    indeks_min_c3 = matriks["C3"].idxmin()
    return {
        "C1": (matriks.loc[indeks_max_c1, "C1"], data.loc[indeks_max_c1, "Nama"]),
        "C2": (matriks.loc[indeks_max_c2, "C2"], data.loc[indeks_max_c2, "Nama"]),
        "C3": (matriks.loc[indeks_min_c3, "C3"], data.loc[indeks_min_c3, "Nama"]),
    }


def normalisasi(matriks: pd.DataFrame) -> pd.DataFrame:
    """Menormalisasi benefit dengan max dan cost dengan min."""
    if not {"C1", "C2", "C3"}.issubset(matriks.columns):
        raise ValueError("Matriks harus memiliki kolom C1, C2, dan C3.")
    if matriks.empty or (matriks[["C1", "C2", "C3"]] <= 0).any().any():
        raise ValueError("Nilai kriteria harus positif dan dataset tidak boleh kosong.")
    hasil = pd.DataFrame(index=matriks.index)
    hasil["r1"] = matriks["C1"] / matriks["C1"].max()
    hasil["r2"] = matriks["C2"] / matriks["C2"].max()
    hasil["r3"] = matriks["C3"].min() / matriks["C3"]
    return hasil


def hitung_preferensi(
    normalisasi_data: pd.DataFrame, bobot: np.ndarray = BOBOT_DEFAULT
) -> pd.Series:
    """Menghitung nilai preferensi SAW sebagai jumlah terbobot."""
    bobot = np.asarray(bobot, dtype=float)
    if bobot.shape != (3,) or not np.isfinite(bobot).all() or (bobot < 0).any():
        raise ValueError("Bobot harus berisi tiga angka non-negatif yang valid.")
    if not np.isclose(bobot.sum(), 1.0):
        raise ValueError(f"Jumlah bobot harus 1.00, aktual {bobot.sum():.6f}.")
    return normalisasi_data.dot(bobot)


def ranking(
    data: pd.DataFrame, bobot: np.ndarray = BOBOT_DEFAULT
) -> pd.DataFrame:
    """Menghitung dan mengurutkan hasil SAW dari data yang telah dikonversi."""
    nilai_normalisasi = normalisasi(bentuk_matriks_keputusan(data))
    preferensi = hitung_preferensi(nilai_normalisasi, bobot)
    hasil = pd.concat(
        [data[["ID", "Nama"]], nilai_normalisasi], axis=1
    )
    hasil["Vi"] = preferensi
    hasil = hasil.sort_values("Vi", ascending=False, kind="mergesort").reset_index(
        drop=True
    )
    hasil["Rank"] = np.arange(1, len(hasil) + 1)
    return hasil[["ID", "Nama", "r1", "r2", "r3", "Vi", "Rank"]]


def tampilkan_hasil(hasil: pd.DataFrame) -> None:
    """Menampilkan tabel peringkat lengkap dan lima alternatif terbaik."""
    format_angka = {
        "r1": "{:.6f}".format,
        "r2": "{:.6f}".format,
        "r3": "{:.6f}".format,
        "Vi": "{:.6f}".format,
        "Rank": "{:d}".format,
    }
    print("\n=== HASIL AKHIR SAW ===")
    print(hasil.to_string(index=False, formatters=format_angka))
    print("\n=== TOP 5 ===")
    print(hasil.head(5).to_string(index=False, formatters=format_angka))


def simpan_hasil(hasil: pd.DataFrame, file_hasil: Path) -> None:
    """Menyimpan tabel hasil pemeringkatan ke CSV."""
    file_hasil.parent.mkdir(parents=True, exist_ok=True)
    hasil.to_csv(file_hasil, index=False, float_format="%.15g")
    print(f"\nHasil CSV tersimpan: {file_hasil}")


def buat_grafik(hasil: pd.DataFrame, file_grafik: Path) -> None:
    """Menyimpan grafik batang horizontal untuk sepuluh alternatif teratas."""
    file_grafik.parent.mkdir(parents=True, exist_ok=True)
    top_10 = hasil.head(10).sort_values("Vi", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 6))
    ax.barh(top_10["Nama"], top_10["Vi"], color="#4472C4")
    ax.set_title("Top 10 Peringkat Alternatif - Metode SAW")
    ax.set_xlabel("Nilai Preferensi (Vi)")
    ax.set_ylabel("Nama Mobil")
    ax.set_xlim(0, 1)
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    fig.tight_layout()
    fig.savefig(file_grafik, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Grafik tersimpan: {file_grafik}")


def periksa_konsistensi(
    data: pd.DataFrame,
    matriks: pd.DataFrame,
    normalisasi_data: pd.DataFrame,
    hasil: pd.DataFrame,
    acuan: dict[str, tuple[float, str]],
    bobot: np.ndarray = BOBOT_DEFAULT,
) -> None:
    """Memeriksa jumlah data, bobot, normalisasi, dan hasil acuan."""
    assert len(data) == 32, f"Jumlah alternatif harus 32, aktual {len(data)}."
    assert np.isclose(bobot.sum(), 1.0), f"Jumlah bobot bukan 1.00: {bobot.sum()}."
    assert np.all(
        (normalisasi_data.to_numpy() >= 0)
        & (normalisasi_data.to_numpy() <= 1)
    ), "Ada nilai normalisasi di luar rentang 0 sampai 1."

    assert acuan["C1"][1] == "Toyota Corolla"
    assert acuan["C2"] == (335.0, "Maserati Bora")
    assert acuan["C3"][1] == "Lotus Europa"
    assert np.isclose(acuan["C1"][0], 14.4123716673, atol=1e-10)
    assert np.isclose(acuan["C3"][0], 686.28525581, atol=1e-8)

    hasil_dibulatkan = hasil.copy()
    hasil_dibulatkan["Vi"] = hasil_dibulatkan["Vi"].round(6)
    top_lima_acuan = [
        ("Lotus Europa", 0.749572),
        ("Toyota Corolla", 0.723114),
        ("Honda Civic", 0.682313),
        ("Fiat 128", 0.674526),
        ("Fiat X1-9", 0.618142),
    ]
    assert list(zip(hasil_dibulatkan.head(5)["Nama"], hasil_dibulatkan.head(5)["Vi"])) == (
        top_lima_acuan
    ), "Top 5 tidak sesuai dengan nilai acuan."
    assert hasil_dibulatkan.iloc[0]["Rank"] == 1
    assert hasil_dibulatkan.iloc[0]["Nama"] == "Lotus Europa"
    assert hasil_dibulatkan.iloc[0]["Vi"] == 0.749572
    assert hasil_dibulatkan.iloc[-1]["Nama"] == "Cadillac Fleetwood"
    assert hasil_dibulatkan.iloc[-1]["Vi"] == 0.394613

    baris_a1 = hasil.loc[hasil["ID"] == "A1"].iloc[0]
    np.testing.assert_allclose(
        baris_a1[["r1", "r2", "r3", "Vi"]].to_numpy(dtype=float),
        [0.619469, 0.328358, 0.577481, 0.523738],
        atol=0.0000005,
    )
    print("\nPemeriksaan konsistensi: BERHASIL (32 alternatif, bobot 1.00, "
          "normalisasi 0-1, dan nilai acuan cocok).")


def main() -> None:
    """Menjalankan seluruh tahapan implementasi metode SAW."""
    if not FILE_DATASET.is_file():
        raise FileNotFoundError(f"File dataset tidak ditemukan: {FILE_DATASET}")

    # Tahap 1: Membaca dataset dan mengambil nama mobil serta mpg, hp, dan wt.
    data_asli = load_data(FILE_DATASET)

    # Tahap 2: Mengonversi satuan kriteria C1 dan C3.
    data_kriteria = konversi(data_asli)

    # Tahap 3: Membentuk dan menampilkan matriks keputusan X.
    matriks = bentuk_matriks_keputusan(data_kriteria)

    # Tahap 4: Menentukan nilai acuan maksimum C1/C2 dan minimum C3.
    acuan = tentukan_nilai_acuan(data_kriteria, matriks)

    # Tahap 5: Menormalisasi kriteria benefit dan cost.
    nilai_normalisasi = normalisasi(matriks)

    # Tahap 6-7: Menghitung nilai preferensi, mengurutkan, dan menetapkan rank.
    hasil = ranking(data_kriteria, BOBOT_DEFAULT)

    # Tahap 8: Menampilkan tabel lengkap dan Top 5.
    tampilkan_hasil(hasil)

    # Tahap 9: Menyimpan tabel hasil dan grafik batang Top 10.
    simpan_hasil(hasil, FILE_HASIL)
    buat_grafik(hasil, FILE_GRAFIK)

    # Tahap 10: Memastikan data dan peringkat sesuai dengan acuan validasi.
    periksa_konsistensi(
        data_asli, matriks, nilai_normalisasi, hasil, acuan, BOBOT_DEFAULT
    )


if __name__ == "__main__":
    main()
