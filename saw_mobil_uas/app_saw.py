from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import streamlit as st

from saw import (
    BOBOT_DEFAULT,
    bentuk_matriks_keputusan,
    konversi,
    load_data,
    normalisasi,
    ranking,
    tentukan_nilai_acuan,
)


FOLDER_PROGRAM = Path(__file__).resolve().parent
FILE_DATASET = FOLDER_PROGRAM / "data" / "raw" / "mtcars.csv"
WARNA_AKSI = "#14532D"
WARNA_NETRAL = "#C8CECA"

st.set_page_config(
    page_title="Pemeringkatan SAW | PDS Udayana",
    page_icon=None,
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;500&family=IBM+Plex+Sans:wght@400;500;600;700&display=swap');

    :root {
        --ink: #1D2320;
        --muted: #59635D;
        --line: #D9DED9;
        --paper: #FAFAF8;
        --surface: #F1F3F0;
        --accent: #14532D;
    }
    html, body, [class*="css"], [data-testid="stAppViewContainer"] {
        font-family: "IBM Plex Sans", sans-serif;
        color: var(--ink);
    }
    [data-testid="stAppViewContainer"] { background: var(--paper); }
    [data-testid="stSidebar"] {
        background: var(--surface);
        border-right: 1px solid var(--line);
    }
    [data-testid="stSidebar"] * { color: var(--ink); }
    h1, h2, h3 { letter-spacing: -0.025em; color: var(--ink); }
    h1 { font-size: 2rem; font-weight: 600; margin-bottom: 0.2rem; }
    h2 { font-size: 1.3rem; font-weight: 600; }
    p, label, [data-testid="stCaptionContainer"] {
        color: var(--muted);
    }
    .eyebrow {
        color: var(--muted);
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.075em;
        text-transform: uppercase;
    }
    .summary-line {
        display: flex;
        flex-wrap: wrap;
        align-items: baseline;
        gap: 8px 24px;
        padding: 16px 0;
        margin: 16px 0 20px;
        border-top: 1px solid var(--line);
        border-bottom: 1px solid var(--line);
    }
    .summary-name {
        color: var(--accent);
        font-size: 1.35rem;
        font-weight: 600;
    }
    .summary-detail { color: var(--muted); font-size: 0.92rem; }
    .summary-number {
        color: var(--ink);
        font-family: "IBM Plex Mono", monospace;
        font-variant-numeric: tabular-nums;
    }
    .validation-badge {
        display: inline-block;
        padding: 3px 8px;
        border: 1px solid var(--accent);
        border-radius: 3px;
        color: var(--accent);
        font-size: 0.78rem;
        font-weight: 500;
    }
    div[data-testid="stDataFrame"] {
        border: 1px solid var(--line);
        border-radius: 3px;
    }
    div[data-testid="stTabs"] button[role="tab"] {
        font-weight: 500;
    }
    div[data-testid="stTabs"] button[aria-selected="true"] {
        color: var(--accent);
    }
    div[data-testid="stButton"] button,
    div[data-testid="stDownloadButton"] button {
        border-radius: 3px;
        border: 1px solid var(--line);
        color: var(--ink);
        background: #FFFFFF;
    }
    div[data-testid="stButton"] button:hover,
    div[data-testid="stDownloadButton"] button:hover {
        border-color: var(--accent);
        color: var(--accent);
    }
    #MainMenu, footer { visibility: hidden; }
    [data-testid="stSidebarCollapsedControl"] {
        visibility: visible !important;
        opacity: 1 !important;
        pointer-events: auto !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Pemeringkatan Mobil dengan Metode SAW")
st.caption("Pemodelan dan Simulasi · Informatika · Universitas Udayana")

with st.sidebar:
    st.markdown("### Bobot kriteria")
    st.caption("Bobot harus berjumlah tepat 1,00. Tidak dilakukan normalisasi otomatis.")

    if st.button("Reset ke default", width="stretch"):
        st.session_state["bobot_c1"] = float(BOBOT_DEFAULT[0])
        st.session_state["bobot_c2"] = float(BOBOT_DEFAULT[1])
        st.session_state["bobot_c3"] = float(BOBOT_DEFAULT[2])
        st.rerun()

    if "bobot_c1" not in st.session_state:
        st.session_state["bobot_c1"] = float(BOBOT_DEFAULT[0])
    if "bobot_c2" not in st.session_state:
        st.session_state["bobot_c2"] = float(BOBOT_DEFAULT[1])
    if "bobot_c3" not in st.session_state:
        st.session_state["bobot_c3"] = float(BOBOT_DEFAULT[2])

    bobot_c1 = st.number_input(
        "C1 · mpg → km/liter (Benefit)",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        format="%.2f",
        key="bobot_c1",
    )
    bobot_c2 = st.number_input(
        "C2 · hp (Benefit)",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        format="%.2f",
        key="bobot_c2",
    )
    bobot_c3 = st.number_input(
        "C3 · wt → kg (Cost)",
        min_value=0.0,
        max_value=1.0,
        step=0.05,
        format="%.2f",
        key="bobot_c3",
    )
    bobot = np.array([bobot_c1, bobot_c2, bobot_c3], dtype=float)
    total_bobot = float(bobot.sum())
    st.markdown(f"**Total bobot**　`{total_bobot:.2f}`")
    bobot_valid = bool(np.isclose(total_bobot, 1.0, atol=1e-9))
    if not bobot_valid:
        st.warning("Jumlah bobot harus 1,00. Hasil tidak dihitung.")

if not bobot_valid:
    st.stop()

try:
    data_asli = load_data(FILE_DATASET)
except FileNotFoundError:
    st.error(f"Dataset tidak ditemukan: `{FILE_DATASET}`")
    st.stop()
except (OSError, ValueError, pd.errors.ParserError) as error:
    st.error(f"Dataset tidak dapat dibaca: {error}")
    st.stop()

if data_asli.empty:
    st.info("Dataset kosong; tidak ada alternatif untuk dihitung.")
    st.stop()

data_kriteria = konversi(data_asli)
matriks = bentuk_matriks_keputusan(data_kriteria)
nilai_normalisasi = normalisasi(matriks)
hasil = ranking(data_kriteria, bobot)
hasil_default = ranking(data_kriteria, BOBOT_DEFAULT)
acuan = tentukan_nilai_acuan(data_kriteria, matriks)

terbaik = hasil.iloc[0]
selisih_peringkat = float(hasil.iloc[0]["Vi"] - hasil.iloc[1]["Vi"])
st.markdown(
    f"""
    <div class="summary-line">
        <span class="eyebrow">Alternatif terbaik</span>
        <span class="summary-name">{terbaik["Nama"]}</span>
        <span class="summary-detail">Nilai Preferensi
            <span class="summary-number">{terbaik["Vi"]:.6f}</span>
        </span>
        <span class="summary-detail">Selisih dengan peringkat 2
            <span class="summary-number">{selisih_peringkat:.6f}</span>
        </span>
    </div>
    """,
    unsafe_allow_html=True,
)

default_sesuai_manual = (
    hasil_default.iloc[0]["Nama"] == "Lotus Europa"
    and np.isclose(hasil_default.iloc[0]["Vi"], 0.749572, atol=0.0000005)
    and hasil_default.iloc[-1]["Nama"] == "Cadillac Fleetwood"
    and np.isclose(hasil_default.iloc[-1]["Vi"], 0.394613, atol=0.0000005)
)
if default_sesuai_manual:
    st.markdown(
        '<span class="validation-badge">Sesuai perhitungan manual · bobot default</span>',
        unsafe_allow_html=True,
    )

tab_hasil, tab_langkah, tab_sensitivitas = st.tabs(
    ["Hasil", "Langkah", "Sensitivitas"]
)

with tab_hasil:
    st.subheader("Hasil pemeringkatan")
    st.caption("Pilih judul kolom untuk mengurutkan tabel. Nilai ditampilkan hingga 6 desimal.")
    styler = (
        hasil.style
        .format(
            {
                "r1": "{:.6f}",
                "r2": "{:.6f}",
                "r3": "{:.6f}",
                "Vi": "{:.6f}",
                "Rank": "{:.0f}",
            }
        )
        .apply(
            lambda baris: [
                "background-color: #F1F3F0" if baris["Rank"] <= 5 else ""
                for _ in baris
            ],
            axis=1,
        )
        .set_properties(
            subset=["r1", "r2", "r3", "Vi", "Rank"],
            **{
                "font-family": "'IBM Plex Mono', monospace",
                "font-variant-numeric": "tabular-nums",
                "text-align": "right",
            },
        )
    )
    st.dataframe(styler, hide_index=True, width="stretch")

    st.subheader("Top 10 · Nilai Preferensi")
    top_10 = hasil.head(10).sort_values("Vi", ascending=True)
    fig, ax = plt.subplots(figsize=(10, 5.2))
    fig.patch.set_facecolor("#FAFAF8")
    ax.set_facecolor("#FAFAF8")
    warna_batang = [
        WARNA_AKSI if rank == 1 else WARNA_NETRAL for rank in top_10["Rank"]
    ]
    bars = ax.barh(top_10["Nama"], top_10["Vi"], color=warna_batang, height=0.66)
    for batang, nilai in zip(bars, top_10["Vi"]):
        ax.annotate(
            f"{nilai:.6f}",
            (batang.get_width(), batang.get_y() + batang.get_height() / 2),
            xytext=(7, 0),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color="#1D2320",
            fontfamily="monospace",
        )
    ax.set_xlim(0, min(1.0, float(top_10["Vi"].max()) + 0.12))
    ax.set_xlabel("Nilai Preferensi (Vi)", color="#1D2320")
    ax.set_ylabel("")
    ax.xaxis.grid(True, color="#E3E6E2", linewidth=0.7)
    ax.set_axisbelow(True)
    ax.tick_params(axis="both", colors="#39423C", labelsize=9, length=0)
    for sisi in ("top", "right", "left"):
        ax.spines[sisi].set_visible(False)
    ax.spines["bottom"].set_color("#D9DED9")
    fig.tight_layout()
    st.pyplot(fig, width="stretch")
    plt.close(fig)

    st.download_button(
        "Unduh hasil CSV",
        data=hasil.to_csv(index=False, float_format="%.15g").encode("utf-8-sig"),
        file_name="hasil_saw.csv",
        mime="text/csv",
    )

with tab_langkah:
    st.subheader("Tahapan perhitungan")
    with st.expander("Matriks keputusan X", expanded=True):
        matriks_tampil = pd.concat(
            [data_kriteria[["ID", "Nama"]], matriks], axis=1
        )
        st.dataframe(
            matriks_tampil.style.format(
                {"C1": "{:.6f}", "C2": "{:.6f}", "C3": "{:.6f}"}
            ).set_properties(
                subset=["C1", "C2", "C3"],
                **{"font-family": "'IBM Plex Mono', monospace", "text-align": "right"},
            ),
            hide_index=True,
            width="stretch",
        )

    with st.expander("Nilai acuan normalisasi"):
        tabel_acuan = pd.DataFrame(
            [
                {
                    "Kriteria": "C1 · mpg → km/liter",
                    "Jenis": "Benefit · maksimum",
                    "Nilai acuan": acuan["C1"][0],
                    "Nama mobil": acuan["C1"][1],
                },
                {
                    "Kriteria": "C2 · hp",
                    "Jenis": "Benefit · maksimum",
                    "Nilai acuan": acuan["C2"][0],
                    "Nama mobil": acuan["C2"][1],
                },
                {
                    "Kriteria": "C3 · wt → kg",
                    "Jenis": "Cost · minimum",
                    "Nilai acuan": acuan["C3"][0],
                    "Nama mobil": acuan["C3"][1],
                },
            ]
        )
        st.dataframe(
            tabel_acuan.style.format({"Nilai acuan": "{:.6f}"}).set_properties(
                subset=["Nilai acuan"],
                **{"font-family": "'IBM Plex Mono', monospace", "text-align": "right"},
            ),
            hide_index=True,
            width="stretch",
        )

    with st.expander("Matriks normalisasi R"):
        normalisasi_tampil = pd.concat(
            [data_kriteria[["ID", "Nama"]], nilai_normalisasi], axis=1
        )
        st.dataframe(
            normalisasi_tampil.style.format(
                {"r1": "{:.6f}", "r2": "{:.6f}", "r3": "{:.6f}"}
            ).set_properties(
                subset=["r1", "r2", "r3"],
                **{"font-family": "'IBM Plex Mono', monospace", "text-align": "right"},
            ),
            hide_index=True,
            width="stretch",
        )

    st.caption(
        f"Bobot aktif: C1 = {bobot[0]:.2f}, C2 = {bobot[1]:.2f}, C3 = {bobot[2]:.2f}. "
        "Normalisasi benefit: x/max(x); cost: min(x)/x."
    )

with tab_sensitivitas:
    st.subheader("Perubahan peringkat Top 5")
    st.caption(
        "Daftar menampilkan gabungan Top 5 bobot default dan Top 5 bobot aktif. "
        "Δ peringkat negatif berarti posisi membaik."
    )
    peta_rank_default = hasil_default.set_index("Nama")["Rank"]
    peta_rank_aktif = hasil.set_index("Nama")["Rank"]
    nama_top5 = list(hasil_default.head(5)["Nama"])
    nama_top5.extend(
        nama for nama in hasil.head(5)["Nama"] if nama not in nama_top5
    )
    sensitivitas = pd.DataFrame(
        [
            {
                "Nama": nama,
                "Rank default": int(peta_rank_default[nama]),
                "Rank bobot aktif": int(peta_rank_aktif[nama]),
                "Δ peringkat": int(peta_rank_aktif[nama] - peta_rank_default[nama]),
            }
            for nama in nama_top5
        ]
    )
    st.dataframe(
        sensitivitas.style.set_properties(
            subset=["Rank default", "Rank bobot aktif", "Δ peringkat"],
            **{"font-family": "'IBM Plex Mono', monospace", "text-align": "right"},
        ),
        hide_index=True,
        width="stretch",
    )
    st.caption(
        f"Bobot default: {BOBOT_DEFAULT[0]:.2f} / {BOBOT_DEFAULT[1]:.2f} / "
        f"{BOBOT_DEFAULT[2]:.2f}. Bobot aktif: {bobot[0]:.2f} / "
        f"{bobot[1]:.2f} / {bobot[2]:.2f}."
    )
