# -*- coding: utf-8 -*-
"""
app.py
Aplikasi web Streamlit untuk visualisasi hasil penelitian skripsi:
"Komparasi Algoritma Machine Learning untuk Klasifikasi Multikelas Curah Hujan
Harian pada Data Luaran KAMAJAYA BRIN"

Aplikasi ini TIDAK menjalankan komputasi CV berat saat dibuka. Seluruh hasil
eksperimen dibaca dari folder results/ dan data/ menggunakan st.cache_data.
"""

from __future__ import annotations

import json
from pathlib import Path
from urllib.parse import quote

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

import pdf_export

# =====================================================================
# KONFIGURASI HALAMAN & PALET WARNA
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Dataset_Cuaca_Jateng_242Hari_6Fitur.csv"
GEOJSON_PATH = BASE_DIR / "data" / "jawa_tengah.geojson"
RESULTS_DIR = BASE_DIR / "results"
ASSETS_DIR = BASE_DIR / "assets"
LOGO_SVG_PATH = ASSETS_DIR / "logo.svg"
LOGO_PNG_PATH = ASSETS_DIR / "logo.png"

st.set_page_config(
    page_title="Klasifikasi Curah Hujan Harian — KAMAJAYA BRIN",
    page_icon=str(LOGO_PNG_PATH) if LOGO_PNG_PATH.exists() else None,
    layout="wide",
    initial_sidebar_state="expanded",
)

WARNA_UTAMA = "#1F7A4A"
WARNA_GELAP = "#0B3B2E"
WARNA_SEDANG = "#3FA36B"
WARNA_MUDA = "#DFF3E6"
WARNA_LATAR = "#F4FAF6"
WARNA_AKSEN = "#E8A317"
WARNA_BIRU = "#1F6FA8"

URUTAN_KELAS = ["Cerah", "Hujan Ringan-Sedang", "Hujan Lebat"]
LABEL_PENDEK_KELAS = {
    "Cerah": "Cerah",
    "Hujan Ringan-Sedang": "Ringan-Sedang",
    "Hujan Lebat": "Lebat",
}
WARNA_KELAS = {
    "Cerah": WARNA_UTAMA,
    "Hujan Ringan-Sedang": WARNA_BIRU,
    "Hujan Lebat": WARNA_AKSEN,
}
WARNA_ALGO = {
    "Random Forest": WARNA_UTAMA,
    "Logistic Regression": WARNA_BIRU,
    "Gaussian Naive Bayes": WARNA_AKSEN,
}
DESKRIPSI_KELAS_BMKG = {
    "Cerah": "Curah hujan harian < 5 mm",
    "Hujan Ringan-Sedang": "Curah hujan harian 5–50 mm",
    "Hujan Lebat": "Curah hujan harian > 50 mm",
}

REQUIRED_RESULT_FILES = [
    "metadata.json",
    "ringkasan_metrik.csv",
    "skor_per_fold.csv",
    "wilcoxon.json",
    "perbandingan_skema.csv",
    "sensitivitas_rasio.csv",
    "uji_label_acak.json",
    "confusion_matrix.json",
    "classification_report.json",
    "feature_importance.csv",
    "ablasi_tanpa_koordinat.json",
    "evaluasi_per_bulan.csv",
    "fold1_resampling.json",
    "oof_klasifikasi_rf.csv",
]

# Struktur menu terkelompok (slug URL, label pendek sidebar 1 baris, judul penuh halaman)
MENU_GRUP = [
    (
        "RINGKASAN",
        [
            ("beranda", "Beranda", "Beranda"),
            ("data", "Data & Distribusi", "Data & Distribusi Kelas"),
            ("peta-harian", "Peta Harian", "Peta Harian"),
        ],
    ),
    (
        "METODE",
        [
            ("pipeline", "Pipeline", "Pipeline & Penyeimbangan"),
            ("penyeimbangan", "Penyeimbangan", "Efektivitas Penyeimbangan"),
        ],
    ),
    (
        "HASIL",
        [
            ("perbandingan", "Perbandingan Model", "Perbandingan Algoritma"),
            ("confusion-matrix", "Confusion Matrix", "Confusion Matrix & Laporan Klasifikasi"),
            ("feature-importance", "Feature Importance", "Feature Importance"),
            ("analisis-tambahan", "Analisis Tambahan", "Analisis Tambahan"),
        ],
    ),
    (
        "LAINNYA",
        [
            ("demo", "Demo Klasifikasi", "Demo Klasifikasi"),
            ("tentang", "Tentang", "Tentang"),
        ],
    ),
]

SLUG_TO_NAMA = {slug: nama_penuh for _, items in MENU_GRUP for slug, _, nama_penuh in items}

# Ikon Lucide garis tipis konsisten (18px, stroke-width 1.75)
LUCIDE_ICONS_SVG = {
    "beranda": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M3 9l9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/></svg>',
    "data": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><line x1="18" y1="20" x2="18" y2="10"/><line x1="12" y1="20" x2="12" y2="4"/><line x1="6" y1="20" x2="6" y2="14"/></svg>',
    "peta-harian": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><path d="M21 10c0 7-9 13-9 13s-9-6-9-13a9 9 0 0 1 18 0z"/><circle cx="12" cy="10" r="3"/></svg>',
    "pipeline": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><line x1="6" y1="3" x2="6" y2="15"/><circle cx="18" cy="6" r="3"/><circle cx="6" cy="18" r="3"/><path d="M18 9a9 9 0 0 1-9 9"/></svg>',
    "penyeimbangan": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><line x1="4" y1="21" x2="4" y2="14"/><line x1="4" y1="10" x2="4" y2="3"/><line x1="12" y1="21" x2="12" y2="12"/><line x1="12" y1="8" x2="12" y2="3"/><line x1="20" y1="21" x2="20" y2="16"/><line x1="20" y1="12" x2="20" y2="3"/><line x1="1" y1="14" x2="7" y2="14"/><line x1="9" y1="8" x2="15" y2="8"/><line x1="17" y1="16" x2="23" y2="16"/></svg>',
    "perbandingan": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="8" r="7"/><polyline points="8.21 13.89 7 23 12 20 17 23 15.79 13.88"/></svg>',
    "confusion-matrix": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="7" height="7"/><rect x="14" y="3" width="7" height="7"/><rect x="14" y="14" width="7" height="7"/><rect x="3" y="14" width="7" height="7"/></svg>',
    "feature-importance": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><line x1="8" y1="6" x2="21" y2="6"/><line x1="8" y1="12" x2="21" y2="12"/><line x1="8" y1="18" x2="21" y2="18"/><line x1="3" y1="6" x2="3.01" y2="6"/><line x1="3" y1="12" x2="3.01" y2="12"/><line x1="3" y1="18" x2="3.01" y2="18"/></svg>',
    "analisis-tambahan": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="4" width="18" height="18" rx="2" ry="2"/><line x1="16" y1="2" x2="16" y2="6"/><line x1="8" y1="2" x2="8" y2="6"/><line x1="3" y1="10" x2="21" y2="10"/></svg>',
    "demo": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><rect x="4" y="4" width="16" height="16" rx="2" ry="2"/><rect x="9" y="9" width="6" height="6"/><line x1="9" y1="1" x2="9" y2="4"/><line x1="15" y1="1" x2="15" y2="4"/><line x1="9" y1="20" x2="9" y2="23"/><line x1="15" y1="20" x2="15" y2="23"/><line x1="20" y1="9" x2="23" y2="9"/><line x1="20" y1="14" x2="23" y2="14"/><line x1="1" y1="9" x2="4" y2="9"/><line x1="1" y1="14" x2="4" y2="14"/></svg>',
    "tentang": '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="black" stroke-width="1.75" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="10"/><line x1="12" y1="16" x2="12" y2="12"/><line x1="12" y1="8" x2="12.01" y2="8"/></svg>',
}


def inline_svg_icon(name: str, color: str = WARNA_UTAMA, size: int = 18) -> str:
    """Mengembalikan SVG Lucide inline tipis tanpa emoji."""
    paths = {
        "database": '<ellipse cx="12" cy="5" rx="9" ry="3"/><path d="M21 12c0 1.66-4 3-9 3s-9-1.34-9-3"/><path d="M3 5v14c0 1.66 4 3 9 3s9-1.34 9-3V5"/>',
        "award": '<circle cx="12" cy="8" r="7"/><polyline points="8.21 13.89 7 23 12 20 17 23 15.79 13.88"/>',
        "check": '<path d="M22 11.08V12a10 10 0 1 1-5.93-9.14"/><polyline points="22 4 12 14.01 9 11.01"/>',
        "repeat": '<polyline points="17 1 21 5 17 9"/><path d="M3 11V9a4 4 0 0 1 4-4h14"/><polyline points="7 23 3 19 7 15"/><path d="M21 13v2a4 4 0 0 1-4 4H3"/>',
    }
    inner = paths.get(name, "")
    return (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{size}" height="{size}" viewBox="0 0 24 24" '
        f'fill="none" stroke="{color}" stroke-width="1.9" stroke-linecap="round" stroke-linejoin="round" '
        f'aria-hidden="true">{inner}</svg>'
    )


def _sidebar_icon_css() -> str:
    """Menghasilkan aturan mask-image CSS untuk tiap item navigasi sidebar (st-key-nav_<slug>)."""
    rules = []
    for slug, svg_str in LUCIDE_ICONS_SVG.items():
        encoded = quote(svg_str, safe="")
        data_uri = f"url(\"data:image/svg+xml;utf8,{encoded}\")"
        rules.append(
            f"""
            section[data-testid="stSidebar"] div.st-key-nav_{slug} button::before {{
                -webkit-mask-image: {data_uri};
                mask-image: {data_uri};
            }}"""
        )
    return "\n".join(rules)


# =====================================================================
# CSS GLOBAL & TIPOGRAFI (SATU FUNGSI TERPUSAT)
# =====================================================================
def inject_css() -> None:
    """Menyuntikkan font Open Sans, sidebar gradasi satu lapis tanpa iframe, dan gaya kartu/halaman."""
    icon_rules = _sidebar_icon_css()
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Open+Sans:ital,wght@0,400;0,500;0,600;0,700;0,800;1,400&display=swap');

        html, body, .stApp {{
            font-family: 'Open Sans', -apple-system, BlinkMacSystemFont, sans-serif;
            background-color: {WARNA_LATAR};
            color: {WARNA_GELAP};
            font-size: 16px;
            line-height: 1.6;
        }}

        .stMarkdown p, .stMarkdown li {{
            font-size: 16px !important;
            line-height: 1.7;
            color: {WARNA_GELAP};
        }}
        .stCaption, [data-testid="stCaptionContainer"] p {{
            font-size: 14px !important;
            color: #2D5A49 !important;
        }}

        /* Animasi masuk halaman halus (200ms) */
        @keyframes pageFadeIn {{
            from {{ opacity: 0; transform: translateY(6px); }}
            to {{ opacity: 1; transform: translateY(0); }}
        }}
        section[data-testid="stMain"] .block-container {{
            animation: pageFadeIn 200ms ease-out;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }}

        /* Sidebar satu lapis utuh tanpa artefak kotak putih (Chrome & Edge) */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, #0B3B2E 0%, #145C3B 100%) !important;
            border-right: none !important;
            box-shadow: none !important;
        }}
        section[data-testid="stSidebar"] > div,
        section[data-testid="stSidebar"] [data-testid="stSidebarContent"],
        section[data-testid="stSidebar"] [data-testid="stSidebarUserContent"],
        section[data-testid="stSidebar"] [data-testid="stSidebarHeader"] {{
            background: transparent !important;
            background-color: transparent !important;
            box-shadow: none !important;
        }}
        /* Tombol tutup/buka sidebar selalu terlihat jelas (tidak tersembunyi sebelum hover) */
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] {{
            opacity: 1 !important;
            visibility: visible !important;
            display: flex !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button {{
            background-color: rgba(255, 255, 255, 0.14) !important;
            border-radius: 10px !important;
            color: #FFFFFF !important;
            transition: background-color 180ms ease !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] button:hover {{
            background-color: rgba(255, 255, 255, 0.25) !important;
        }}
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] span,
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] [data-testid="stIconMaterial"],
        section[data-testid="stSidebar"] [data-testid="stSidebarCollapseButton"] svg {{
            color: #FFFFFF !important;
            fill: #FFFFFF !important;
        }}
        [data-testid="stExpandSidebarButton"],
        [data-testid="stSidebarCollapsedControl"] button {{
            opacity: 1 !important;
            visibility: visible !important;
            background-color: {WARNA_MUDA} !important;
            border: 1px solid #B7DEC5 !important;
            border-radius: 10px !important;
            color: {WARNA_GELAP} !important;
        }}
        [data-testid="stExpandSidebarButton"] span,
        [data-testid="stExpandSidebarButton"] [data-testid="stIconMaterial"],
        [data-testid="stSidebarCollapsedControl"] button svg {{
            color: {WARNA_GELAP} !important;
            fill: {WARNA_GELAP} !important;
        }}

        /* Header sidebar */
        .sidebar-brand {{
            display: flex;
            align-items: center;
            gap: 12px;
            padding: 2px 10px 16px 10px;
            border-bottom: 1px solid rgba(214, 239, 224, 0.16);
            margin-bottom: 6px;
        }}
        .sidebar-brand-title {{
            font-size: 15.5px;
            font-weight: 700;
            color: #FFFFFF;
            line-height: 1.25;
        }}
        .sidebar-brand-sub {{
            font-size: 12px;
            font-weight: 500;
            letter-spacing: 0.04em;
            color: rgba(214, 239, 224, 0.78);
            margin-top: 2px;
        }}

        /* Label grup menu sidebar */
        .nav-group-label {{
            font-size: 11.5px !important;
            font-weight: 700 !important;
            letter-spacing: 0.09em;
            text-transform: uppercase;
            color: rgba(214, 239, 224, 0.72) !important;
            padding: 12px 12px 4px 12px;
            margin: 0;
        }}

        /* Tombol navigasi sidebar native (menghilangkan gaya tombol default Streamlit) */
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] {{
            margin-bottom: 1px !important;
        }}
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] button {{
            width: 100% !important;
            justify-content: flex-start !important;
            text-align: left !important;
            background: transparent !important;
            background-color: transparent !important;
            border: none !important;
            border-left: 3px solid transparent !important;
            border-radius: 0 999px 999px 0 !important;
            padding: 8px 14px 8px 12px !important;
            min-height: 38px !important;
            color: #D6EFE0 !important;
            font-weight: 500 !important;
            font-size: 15px !important;
            box-shadow: none !important;
            gap: 11px !important;
            transition: background-color 180ms ease, color 180ms ease, border-color 180ms ease !important;
        }}
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] button > div,
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] button [data-testid="stMarkdownContainer"] {{
            flex: 0 1 auto !important;
            width: auto !important;
            margin: 0 !important;
            text-align: left !important;
        }}
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] button p {{
            font-size: 15px !important;
            font-weight: 500 !important;
            color: inherit !important;
            white-space: nowrap !important;
            overflow: hidden !important;
            text-overflow: ellipsis !important;
            margin: 0 !important;
            line-height: 1.35 !important;
        }}
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] button::before {{
            content: "";
            width: 18px;
            height: 18px;
            min-width: 18px;
            display: inline-block;
            background-color: currentColor;
            -webkit-mask-repeat: no-repeat;
            mask-repeat: no-repeat;
            -webkit-mask-position: center;
            mask-position: center;
            -webkit-mask-size: 18px 18px;
            mask-size: 18px 18px;
            transition: transform 180ms ease;
        }}
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] button:hover {{
            background-color: rgba(255, 255, 255, 0.10) !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] button:hover::before {{
            transform: translateX(2.5px);
        }}
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] button:focus-visible {{
            outline: 2px solid #8FD0A8 !important;
            outline-offset: 2px !important;
        }}

        /* State aktif: aksen kiri 3px #8FD0A8 + latar putih transparan 14%, ujung kanan membulat */
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[kind="primary"] {{
            background-color: rgba(255, 255, 255, 0.14) !important;
            border-left: 3px solid #8FD0A8 !important;
            color: #FFFFFF !important;
        }}
        section[data-testid="stSidebar"] div[class*="st-key-nav_"] button[kind="primary"] p {{
            font-weight: 600 !important;
            color: #FFFFFF !important;
        }}
        {icon_rules}

        /* Footer sidebar: teks polos dengan pemisah garis tipis (bukan kartu bergaris) */
        .sidebar-footer {{
            margin-top: 18px;
            padding: 14px 10px 6px 10px;
            border-top: 1px solid rgba(214, 239, 224, 0.18);
            font-size: 13px;
            line-height: 1.65;
        }}
        .sidebar-footer-row {{
            margin-bottom: 4px;
        }}
        .sidebar-footer-lbl {{
            color: rgba(214, 239, 224, 0.65);
        }}
        .sidebar-footer-val {{
            color: #FFFFFF;
            font-weight: 600;
        }}

        /* Kartu grafik & metrik: tipis/halus, tanpa kesan kotak-kotak berlebihan */
        div[data-testid="stVerticalBlockBorderWrapper"] {{
            background-color: #FFFFFF;
            border: 1px solid #E3EFE7 !important;
            border-radius: 18px !important;
            padding: 20px 24px !important;
            box-shadow: 0 4px 18px rgba(11, 59, 46, 0.045);
            margin-bottom: 20px;
        }}

        div[data-testid="stMetric"] {{
            background-color: #FFFFFF;
            border: 1px solid #E3EFE7;
            border-radius: 16px;
            padding: 16px 20px;
            box-shadow: 0 3px 12px rgba(11, 59, 46, 0.04);
        }}
        div[data-testid="stMetric"] label,
        div[data-testid="stMetric"] [data-testid="stMetricLabel"] p {{
            font-size: 14px !important;
            font-weight: 600 !important;
            color: #2B5947 !important;
        }}
        div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
            font-size: 34px !important;
            font-weight: 800 !important;
            color: {WARNA_GELAP} !important;
            line-height: 1.2 !important;
        }}
        div[data-testid="stMetric"] [data-testid="stMetricDelta"] {{
            font-size: 14px !important;
        }}

        /* Header atas halaman */
        .top-header-bar {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: space-between;
            gap: 12px;
            padding: 0 0 18px 0;
            margin-bottom: 8px;
        }}
        .page-title {{
            font-size: 32px;
            font-weight: 700;
            color: {WARNA_GELAP};
            margin: 0;
            line-height: 1.25;
        }}
        .section-title {{
            font-size: 21px;
            font-weight: 600;
            color: {WARNA_GELAP};
            margin: 0 0 12px 0;
            line-height: 1.35;
        }}
        .skema-pill {{
            display: inline-flex;
            align-items: center;
            gap: 8px;
            background-color: {WARNA_MUDA};
            color: {WARNA_GELAP};
            border: 1px solid #C5E4D0;
            padding: 6px 14px;
            border-radius: 999px;
            font-size: 14px;
            font-weight: 600;
        }}
        .skema-pill-dot {{
            width: 8px;
            height: 8px;
            border-radius: 50%;
            background-color: {WARNA_UTAMA};
            display: inline-block;
        }}
        .top-header-bar-with-pdf {{
            padding: 0 0 8px 0;
            margin-bottom: 4px;
            justify-content: flex-start;
            gap: 14px;
        }}
        div[data-testid="stDownloadButton"] {{
            display: flex;
            justify-content: flex-end;
            margin-top: 24px !important;
        }}
        div[data-testid="stDownloadButton"] button,
        div[data-testid="stDownloadButton"] a {{
            background-color: #FFFFFF !important;
            color: {WARNA_UTAMA} !important;
            border: 1.5px solid {WARNA_UTAMA} !important;
            border-radius: 10px !important;
            font-weight: 600 !important;
            font-size: 14px !important;
            padding: 0.42rem 0.95rem !important;
            white-space: nowrap !important;
            box-shadow: 0 1px 4px rgba(11, 59, 46, 0.06) !important;
            transition: background-color 0.15s ease, color 0.15s ease !important;
        }}
        div[data-testid="stDownloadButton"] button:hover,
        div[data-testid="stDownloadButton"] a:hover {{
            background-color: {WARNA_MUDA} !important;
            color: {WARNA_GELAP} !important;
            border-color: {WARNA_UTAMA} !important;
        }}
        div[data-testid="stDownloadButton"] button p,
        div[data-testid="stDownloadButton"] a p {{
            font-weight: 600 !important;
            font-size: 14px !important;
            color: inherit !important;
        }}
        [data-testid="InputInstructions"] {{
            display: none !important;
        }}
        .skema-banner {{
            border-left: 3px solid {WARNA_UTAMA};
            padding: 4px 0 4px 14px;
            margin-bottom: 22px;
            font-size: 14.5px;
            color: #2A5243;
        }}

        /* Kartu sambutan Beranda */
        .welcome-wrap {{
            display: flex;
            align-items: center;
            justify-content: space-between;
            gap: 20px;
        }}
        .welcome-title {{
            font-size: 21px;
            font-weight: 700;
            color: {WARNA_GELAP};
            margin: 0 0 8px 0;
            line-height: 1.35;
        }}
        .welcome-desc {{
            font-size: 16px;
            color: #2A5243;
            margin: 0 0 14px 0;
            line-height: 1.6;
        }}
        .welcome-meta {{
            display: flex;
            flex-wrap: wrap;
            gap: 8px;
        }}
        .meta-chip {{
            background-color: {WARNA_LATAR};
            border: 1px solid #D5EBDD;
            color: {WARNA_GELAP};
            padding: 4px 11px;
            border-radius: 999px;
            font-size: 13.5px;
            font-weight: 600;
            white-space: nowrap;
            flex-shrink: 0;
        }}

        .perf-big-num {{
            font-size: 38px;
            font-weight: 800;
            color: {WARNA_GELAP};
            line-height: 1.1;
        }}
        .perf-sub {{
            font-size: 14px;
            color: #3B6656;
            margin-top: 4px;
        }}

        /* Donut/ring progress grid */
        .ring-grid {{
            display: grid;
            grid-template-columns: repeat(2, minmax(0, 1fr));
            gap: 16px 12px;
            margin-top: 8px;
        }}
        .ring-item {{
            display: flex;
            flex-direction: column;
            align-items: center;
            text-align: center;
        }}
        .ring-label {{
            font-size: 14px;
            font-weight: 600;
            color: {WARNA_GELAP};
            margin-top: 6px;
            line-height: 1.3;
        }}

        /* Temuan kunci / event timeline cards */
        .event-item {{
            display: flex;
            align-items: flex-start;
            gap: 12px;
            background-color: {WARNA_LATAR};
            border-radius: 14px;
            padding: 12px 14px;
            margin-bottom: 12px;
            border: 1px solid #E3EFE7;
            transition: transform 180ms ease, box-shadow 180ms ease;
        }}
        .event-item:hover {{
            transform: translateY(-1px);
            box-shadow: 0 4px 12px rgba(11, 59, 46, 0.06);
        }}
        .event-item.highlight {{
            background: linear-gradient(135deg, {WARNA_UTAMA} 0%, {WARNA_SEDANG} 100%);
            color: #FFFFFF;
            border: none;
        }}
        .event-item.highlight .event-title,
        .event-item.highlight .event-body,
        .event-item.highlight b,
        .event-item.highlight i {{
            color: #FFFFFF !important;
        }}
        .event-num {{
            min-width: 32px;
            height: 32px;
            border-radius: 10px;
            background-color: #FFFFFF;
            color: {WARNA_UTAMA} !important;
            font-weight: 700;
            font-size: 14.5px;
            display: flex;
            align-items: center;
            justify-content: center;
            box-shadow: 0 2px 6px rgba(11, 59, 46, 0.07);
            flex-shrink: 0;
        }}
        .event-item.highlight .event-num {{
            background-color: #FFFFFF !important;
            color: {WARNA_UTAMA} !important;
        }}
        .event-title {{
            font-size: 15px;
            font-weight: 700;
            margin: 0 0 3px 0;
        }}
        .event-body {{
            font-size: 14px;
            margin: 0;
            line-height: 1.5;
        }}

        /* Kotak interpretasi dan catatan akademik */
        .interp-box {{
            border-left: 3px solid {WARNA_UTAMA};
            padding: 6px 0 6px 14px;
            margin-top: 10px;
            font-size: 15px;
            color: {WARNA_GELAP};
            line-height: 1.65;
        }}
        .accent-box {{
            background-color: #FFF9EB;
            border: 1px solid #F5DBA0;
            border-left: 4px solid {WARNA_AKSEN};
            padding: 14px 18px;
            border-radius: 12px;
            color: {WARNA_GELAP};
            font-size: 15px;
            margin-bottom: 18px;
        }}

        /* Diagram alur pipeline responsif */
        .pipeline-wrap {{
            display: flex;
            flex-wrap: wrap;
            align-items: center;
            justify-content: center;
            gap: 12px;
            padding: 14px 6px;
        }}
        .pipe-step {{
            background: {WARNA_MUDA};
            border: 1px solid #B7DEC5;
            border-radius: 14px;
            padding: 12px 16px;
            min-width: 150px;
            text-align: center;
            color: {WARNA_GELAP};
            font-size: 14.5px;
        }}
        .pipe-step.accent {{
            background: #FFF6E0;
            border-color: #F0CA7A;
        }}
        .pipe-step.dark {{
            background: {WARNA_GELAP};
            border-color: {WARNA_GELAP};
            color: #FFFFFF;
        }}
        .pipe-arrow {{
            font-size: 20px;
            font-weight: 700;
            color: {WARNA_UTAMA};
        }}

        /* ==============================================================
           HALAMAN TENTANG: MENGALIR, RINGAN, TANPA KARTU KOTAK-KOTAK
           ============================================================== */
        .tentang-prose {{
            max-width: 72ch;
            font-size: 16px;
            line-height: 1.7;
            color: #1F4738;
            margin: 0 0 28px 0;
        }}
        .tentang-section-head {{
            font-size: 21px;
            font-weight: 600;
            color: {WARNA_GELAP};
            margin: 30px 0 14px 0;
            line-height: 1.3;
        }}

        /* Garis waktu metodologi horizontal 4 langkah */
        .timeline-grid {{
            position: relative;
            display: grid;
            grid-template-columns: repeat(4, minmax(0, 1fr));
            gap: 24px;
            margin: 18px 0 34px 0;
            padding-top: 4px;
        }}
        .timeline-grid::before {{
            content: "";
            position: absolute;
            top: 33px;
            left: 14px;
            right: 40px;
            height: 2px;
            background: linear-gradient(90deg, {WARNA_UTAMA} 0%, #BCE2CA 100%);
            z-index: 0;
        }}
        .timeline-step {{
            position: relative;
            z-index: 1;
            transition: transform 180ms ease;
        }}
        .timeline-step:hover {{
            transform: translateY(-2px);
        }}
        .timeline-num {{
            font-size: 12.5px;
            font-weight: 700;
            letter-spacing: 0.06em;
            color: {WARNA_UTAMA};
            margin-bottom: 6px;
        }}
        .timeline-dot {{
            width: 14px;
            height: 14px;
            border-radius: 50%;
            background-color: {WARNA_UTAMA};
            border: 3px solid {WARNA_LATAR};
            box-shadow: 0 0 0 2px {WARNA_UTAMA};
            margin-bottom: 12px;
        }}
        .timeline-title {{
            font-size: 16px;
            font-weight: 600;
            color: {WARNA_GELAP};
            margin-bottom: 6px;
        }}
        .timeline-desc {{
            font-size: 14.5px;
            line-height: 1.65;
            color: #2A5243;
            margin: 0;
        }}

        /* Keterbatasan penelitian: angka besar hijau pudar di kiri, tanpa kotak */
        .limit-list {{
            max-width: 74ch;
            margin: 10px 0 32px 0;
        }}
        .limit-item {{
            display: flex;
            align-items: flex-start;
            gap: 22px;
            padding: 14px 0;
        }}
        .limit-num {{
            font-size: 32px;
            font-weight: 700;
            line-height: 1;
            color: rgba(31, 122, 74, 0.34);
            min-width: 44px;
            padding-top: 2px;
            user-select: none;
        }}
        .limit-title {{
            font-size: 16.5px;
            font-weight: 600;
            color: {WARNA_GELAP};
            margin: 0 0 5px 0;
            line-height: 1.4;
        }}
        .limit-desc {{
            font-size: 15.5px;
            line-height: 1.7;
            color: #244C3D;
            margin: 0;
        }}

        /* Peneliti & Pembimbing: satu garis tipis di atas, 3 kolom longgar, avatar monogram */
        .team-divider {{
            border: none;
            border-top: 1px solid #D5E8DC;
            margin: 28px 0 24px 0;
        }}
        .team-grid {{
            display: grid;
            grid-template-columns: repeat(3, minmax(0, 1fr));
            gap: 28px;
            margin-top: 16px;
        }}
        .team-person {{
            display: flex;
            align-items: center;
            gap: 16px;
            padding: 6px 0;
            transition: transform 180ms ease;
        }}
        .team-person:hover {{
            transform: translateY(-2px);
        }}
        .avatar-monogram {{
            width: 52px;
            height: 52px;
            min-width: 52px;
            border-radius: 50%;
            background: linear-gradient(135deg, #DFF3E6 0%, #9BD6B3 100%);
            color: {WARNA_GELAP};
            font-size: 17px;
            font-weight: 700;
            display: flex;
            align-items: center;
            justify-content: center;
            letter-spacing: 0.03em;
            box-shadow: 0 3px 10px rgba(11, 59, 46, 0.08);
        }}
        .team-name {{
            font-size: 16px;
            font-weight: 600;
            color: {WARNA_GELAP};
            line-height: 1.35;
        }}
        .team-role {{
            font-size: 14px;
            color: #4B7363;
            margin-top: 2px;
        }}

        /* Penyesuaian layar kecil / HP (<768px) */
        @media (max-width: 768px) {{
            .page-title {{
                font-size: 24px;
            }}
            .section-title, .tentang-section-head {{
                font-size: 19px;
            }}
            .welcome-wrap {{
                flex-direction: column;
                align-items: flex-start;
            }}
            .welcome-svg {{
                display: none;
            }}
            .pipe-arrow {{
                transform: rotate(90deg);
            }}
            div[data-testid="stMetric"] [data-testid="stMetricValue"] {{
                font-size: 28px !important;
            }}
            .timeline-grid {{
                grid-template-columns: 1fr;
                gap: 20px;
                padding-left: 22px;
            }}
            .timeline-grid::before {{
                top: 12px;
                bottom: 12px;
                left: 6px;
                right: auto;
                width: 2px;
                height: auto;
                background: linear-gradient(180deg, {WARNA_UTAMA} 0%, #BCE2CA 100%);
            }}
            .timeline-dot {{
                position: absolute;
                left: -22px;
                top: 18px;
                margin-bottom: 0;
            }}
            .team-grid {{
                grid-template-columns: 1fr;
                gap: 18px;
            }}
            .limit-item {{
                gap: 14px;
            }}
            .limit-num {{
                font-size: 26px;
                min-width: 34px;
            }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


# =====================================================================
# FUNGSI PEMFORMATAN INDONESIA (DESIMAL KOMA & PEMISAH RIBUAN TITIK)
# =====================================================================
def fmt_id(val: float | int | None, decimals: int = 2, suffix: str = "", signed: bool = False) -> str:
    """Memformat angka ke gaya Indonesia (titik ribuan, koma desimal)."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    prefix = "+" if signed and val > 0 else ""
    s = f"{float(val):,.{decimals}f}"
    s = s.replace(",", "_").replace(".", ",").replace("_", ".")
    return f"{prefix}{s}{suffix}"


def fmt_int(val: int | float | None) -> str:
    """Memformat bilangan bulat dengan pemisah ribuan titik."""
    if val is None or (isinstance(val, float) and np.isnan(val)):
        return "—"
    return f"{int(round(val)):,}".replace(",", ".")


def fmt_mean_std(mean_val: float, std_val: float, decimals: int = 2, suffix: str = "%") -> str:
    """Memformat nilai rata-rata ± simpangan baku dalam gaya Indonesia."""
    return f"{fmt_id(mean_val, decimals)} ± {fmt_id(std_val, decimals)}{suffix}"


def apply_plotly_theme(
    fig: go.Figure,
    height: int = 400,
    margin_b: int = 72,
    margin_t: int = 24,
    legend_bottom: bool = True,
) -> go.Figure:
    """
    Menerapkan tema hijau bersih, ukuran font besar (>=14px), dan legenda bawah
    agar tidak pernah bertumpuk dengan judul atau label sumbu.
    """
    layout_kwargs = dict(
        separators=",.",
        font=dict(family="'Open Sans', sans-serif", color=WARNA_GELAP, size=14),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(244,250,246,0.6)",
        margin=dict(l=24, r=20, t=margin_t, b=margin_b),
        height=height,
        hoverlabel=dict(
            bgcolor="#FFFFFF",
            font_color=WARNA_GELAP,
            font_size=14,
            bordercolor=WARNA_UTAMA,
        ),
    )
    if legend_bottom:
        layout_kwargs["legend"] = dict(
            orientation="h",
            yanchor="top",
            y=-0.22,
            xanchor="center",
            x=0.5,
            font=dict(size=14, color=WARNA_GELAP),
            title=None,
        )
    fig.update_layout(**layout_kwargs)
    fig.update_xaxes(
        gridcolor="#E1EFE6",
        zerolinecolor="#C5E2D0",
        tickfont=dict(size=14, color=WARNA_GELAP),
        title_font=dict(size=15, color=WARNA_GELAP),
        automargin=True,
    )
    fig.update_yaxes(
        gridcolor="#E1EFE6",
        zerolinecolor="#C5E2D0",
        tickfont=dict(size=14, color=WARNA_GELAP),
        title_font=dict(size=15, color=WARNA_GELAP),
        automargin=True,
    )
    return fig


def render_page_header(judul: str, skema_teks: str | None = None) -> None:
    """Menampilkan bar atas dengan judul halaman (32px) dan lencana skema aktif di kanan."""
    badge_html = ""
    if skema_teks:
        badge_html = (
            f'<div class="skema-pill">'
            f'<span class="skema-pill-dot"></span>'
            f'<span>Skema Aktif: {skema_teks}</span>'
            f"</div>"
        )
    st.markdown(
        f"""
        <div class="top-header-bar">
            <h1 class="page-title">{judul}</h1>
            {badge_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_page_header_dengan_pdf(judul: str, skema_teks: str | None = None):
    """Menampilkan header halaman dengan tombol Unduh PDF sejajar judul di kanan atas."""
    col_hdr, col_dl = st.columns([3.8, 1.05], vertical_alignment="top")
    with col_hdr:
        badge_html = ""
        if skema_teks:
            badge_html = (
                f'<div class="skema-pill">'
                f'<span class="skema-pill-dot"></span>'
                f'<span>Skema Aktif: {skema_teks}</span>'
                f"</div>"
            )
        st.markdown(
            f"""
            <div class="top-header-bar top-header-bar-with-pdf">
                <h1 class="page-title">{judul}</h1>
                {badge_html}
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_dl:
        dl_slot = st.empty()
    return dl_slot


def _susun_df_cmp_skema(daftar_skema: list[str], by_skema_cr: dict, algo_pilih: str) -> pd.DataFrame:
    """Menyusun tabel perbandingan 4 skema penyeimbangan untuk kelas Hujan Lebat dan metrik global."""
    rows_cmp = []
    for sk in daftar_skema:
        cr_s = by_skema_cr[sk][algo_pilih]
        hl = cr_s["Hujan Lebat"]
        rows_cmp.append(
            {
                "Skema": sk,
                "Presisi Lebat": hl["precision"] * 100,
                "Recall Lebat": hl["recall"] * 100,
                "F1 Lebat": hl["f1-score"] * 100,
                "F1 Macro": cr_s["macro avg"]["f1-score"] * 100,
                "Akurasi": cr_s["accuracy"] * 100,
            }
        )
    return pd.DataFrame(rows_cmp)


def render_section_title(judul: str) -> None:
    """Menampilkan judul bagian berukuran 21px semi-bold."""
    st.markdown(f'<h2 class="section-title">{judul}</h2>', unsafe_allow_html=True)


def render_skema_banner(judul_skema: str, catatan: str) -> None:
    """Menampilkan keterangan skema penyeimbangan di halaman hasil model tanpa kotak berat."""
    st.markdown(
        f'<div class="skema-banner"><b>Skema Penyeimbangan:</b> {judul_skema} — {catatan}</div>',
        unsafe_allow_html=True,
    )


def render_interp(text: str) -> None:
    """Menampilkan satu kalimat interpretasi jujur di bawah grafik."""
    st.markdown(f'<div class="interp-box"><b>Interpretasi:</b> {text}</div>', unsafe_allow_html=True)


def svg_ring_gauge(pct: float, label: str, warna: str, subtitle: str = "") -> str:
    """Membuat SVG ring progress bergaya modern dengan persentase di tengah."""
    radius = 38
    keliling = 2 * np.pi * radius
    clamped = max(0.0, min(100.0, float(pct)))
    dash_filled = keliling * (clamped / 100.0)
    dash_empty = keliling - dash_filled
    sub_html = f'<div style="font-size:12.5px; color:#4D7565;">{subtitle}</div>' if subtitle else ""
    return f"""
    <div class="ring-item">
        <svg width="102" height="102" viewBox="0 0 100 100" aria-label="{label}">
            <circle cx="50" cy="50" r="{radius}" fill="none" stroke="#E5F2EA" stroke-width="10"/>
            <circle cx="50" cy="50" r="{radius}" fill="none" stroke="{warna}" stroke-width="10"
                stroke-linecap="round"
                stroke-dasharray="{dash_filled:.2f} {dash_empty:.2f}"
                transform="rotate(-90 50 50)"/>
            <text x="50" y="54" text-anchor="middle" font-family="Open Sans, sans-serif"
                  font-size="17" font-weight="800" fill="{WARNA_GELAP}">{fmt_id(pct, 1, "%")}</text>
        </svg>
        <div class="ring-label">{label}</div>
        {sub_html}
    </div>
    """


def keterangan_skema_teks(nama_skema: str, k_folds: int) -> str:
    """Mengembalikan keterangan skema penyeimbangan yang jelas dan konsisten."""
    if nama_skema == "Tanpa penyeimbang":
        return f"Tanpa penyeimbang data (data latih apa adanya) | Stratified {fmt_int(k_folds)}-Fold CV"
    return (
        f"{nama_skema} (penyeimbangan hanya pada data latih tiap fold, data uji tetap asli) "
        f"| Stratified {fmt_int(k_folds)}-Fold CV"
    )


# =====================================================================
# PEMUATAN DATA & HASIL (SEMUA PAKAI st.cache_data)
# =====================================================================
def periksa_kelengkapan_berkas() -> tuple[list[str], bool]:
    """Memeriksa keberadaan folder results/ dan dataset."""
    hilang = [f for f in REQUIRED_RESULT_FILES if not (RESULTS_DIR / f).exists()]
    data_ada = DATA_PATH.exists()
    return hilang, data_ada


@st.cache_data(show_spinner=False)
def muat_semua_hasil() -> dict:
    """Memuat seluruh berkas hasil pra-komputasi dari folder results/."""
    data = {}
    data["meta"] = json.loads((RESULTS_DIR / "metadata.json").read_text(encoding="utf-8"))
    data["ringkasan"] = pd.read_csv(RESULTS_DIR / "ringkasan_metrik.csv")
    data["skor_fold"] = pd.read_csv(RESULTS_DIR / "skor_per_fold.csv")
    data["wilcoxon"] = json.loads((RESULTS_DIR / "wilcoxon.json").read_text(encoding="utf-8"))
    data["perbandingan_skema"] = pd.read_csv(RESULTS_DIR / "perbandingan_skema.csv")
    data["sensitivitas"] = pd.read_csv(RESULTS_DIR / "sensitivitas_rasio.csv")
    data["uji_acak"] = json.loads((RESULTS_DIR / "uji_label_acak.json").read_text(encoding="utf-8"))
    data["cm"] = json.loads((RESULTS_DIR / "confusion_matrix.json").read_text(encoding="utf-8"))
    data["cr"] = json.loads((RESULTS_DIR / "classification_report.json").read_text(encoding="utf-8"))
    data["importance"] = pd.read_csv(RESULTS_DIR / "feature_importance.csv")
    data["ablasi"] = json.loads((RESULTS_DIR / "ablasi_tanpa_koordinat.json").read_text(encoding="utf-8"))
    data["per_bulan"] = pd.read_csv(RESULTS_DIR / "evaluasi_per_bulan.csv")
    data["fold1"] = json.loads((RESULTS_DIR / "fold1_resampling.json").read_text(encoding="utf-8"))
    data["oof"] = pd.read_csv(RESULTS_DIR / "oof_klasifikasi_rf.csv", parse_dates=["XTIME"])
    return data


@st.cache_data(show_spinner=False)
def muat_dataset_bersih(fitur: tuple[str, ...]) -> pd.DataFrame:
    """Memuat dataset mentah dan menerapkan pembersihan identik dengan skripsi.py."""
    df = pd.read_csv(DATA_PATH, parse_dates=["XTIME"])
    df = (
        df[df["LABEL_CUACA"] != "Tidak Terdefinisi"]
        .dropna(subset=list(fitur) + ["LABEL_CUACA"])
        .reset_index(drop=True)
    )
    return df


@st.cache_data(show_spinner=False)
def muat_geojson_jateng() -> dict | None:
    """Memuat batas GeoJSON Jawa Tengah jika tersedia."""
    if GEOJSON_PATH.exists():
        return json.loads(GEOJSON_PATH.read_text(encoding="utf-8"))
    return None


@st.cache_resource(show_spinner="Melatih model Random Forest (SMOTE -> ADASYN) pada seluruh data untuk demo...")
def latih_model_demo(fitur: tuple[str, ...], rasio_smote: float, seed: int):
    """
    Melatih pipeline SMOTE -> ADASYN + Random Forest pada seluruh dataset
    untuk halaman Demo Klasifikasi (identik dengan konfigurasi skripsi.py).
    """
    df = muat_dataset_bersih(fitur)
    le = LabelEncoder().fit(df["LABEL_CUACA"])
    idx_lebat = int(le.transform(["Hujan Lebat"])[0])
    X = df[list(fitur)].to_numpy()
    y = le.transform(df["LABEL_CUACA"])

    def target_lebat(rasio: float):
        def f(y_):
            n = np.bincount(y_)
            return {idx_lebat: int(rasio * n.max())}

        return f

    pipeline = ImbPipeline(
        [
            ("smote", SMOTE(random_state=seed, k_neighbors=5, sampling_strategy=target_lebat(rasio_smote))),
            ("adasyn", ADASYN(random_state=seed, n_neighbors=5, sampling_strategy="minority")),
            ("clf", RandomForestClassifier(n_estimators=100, random_state=seed, n_jobs=-1)),
        ]
    )
    pipeline.fit(X, y)

    stats = {
        col: {
            "min": float(df[col].min()),
            "max": float(df[col].max()),
            "median": float(df[col].median()),
        }
        for col in fitur
    }
    return pipeline, le, stats


# =====================================================================
# HELPER PETA PLOTLY & HEATMAP KONTRAS OTOMATIS
# =====================================================================
def buat_peta_titik(
    df_pts: pd.DataFrame,
    kolom_warna: str,
    map_style: str,
    geojson_data: dict | None = None,
    hover_cols: list[str] | None = None,
    height: int = 440,
) -> go.Figure:
    """Membuat peta titik interaktif Jawa Tengah menggunakan Plotly tanpa token."""
    hover_cols = hover_cols or []
    use_map_api = hasattr(go, "Scattermap")
    fig = go.Figure()

    if geojson_data is not None:
        coords_multi = geojson_data.get("geometry", {}).get("coordinates", [])
        for poly in coords_multi:
            for ring in poly:
                lons = [pt[0] for pt in ring]
                lats = [pt[1] for pt in ring]
                trace_cls = go.Scattermap if use_map_api else go.Scattermapbox
                fig.add_trace(
                    trace_cls(
                        lon=lons,
                        lat=lats,
                        mode="lines",
                        line=dict(width=1.5, color=WARNA_GELAP),
                        opacity=0.45,
                        name="Batas Jawa Tengah",
                        hoverinfo="skip",
                        showlegend=False,
                    )
                )

    for kls in URUTAN_KELAS:
        sub = df_pts[df_pts[kolom_warna] == kls]
        if sub.empty:
            continue
        customdata = sub[hover_cols].to_numpy() if hover_cols else None
        hover_parts = [f"<b>{kls}</b>", "Bujur: %{lon:.3f}", "Lintang: %{lat:.3f}"]
        for i, col in enumerate(hover_cols):
            hover_parts.append(f"{col}: %{{customdata[{i}]}}")
        hovertemplate = "<br>".join(hover_parts) + "<extra></extra>"

        trace_cls = go.Scattermap if use_map_api else go.Scattermapbox
        fig.add_trace(
            trace_cls(
                lon=sub["XLONG"],
                lat=sub["XLAT"],
                mode="markers",
                marker=dict(size=10.5, color=WARNA_KELAS[kls], opacity=0.92),
                name=kls,
                customdata=customdata,
                hovertemplate=hovertemplate,
            )
        )

    center = dict(
        lat=float(df_pts["XLAT"].mean()),
        lon=float(df_pts["XLONG"].mean()),
    )
    map_cfg = dict(style=map_style, center=center, zoom=6.8)
    if use_map_api:
        fig.update_layout(map=map_cfg)
    else:
        fig.update_layout(mapbox=map_cfg)

    fig.update_layout(
        font=dict(family="'Open Sans', sans-serif", color=WARNA_GELAP, size=14),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.04,
            xanchor="center",
            x=0.5,
            font=dict(size=14, color=WARNA_GELAP),
            title=None,
        ),
        margin=dict(l=8, r=8, t=12, b=52),
        height=height,
        separators=",.",
        paper_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def buat_heatmap_kontras(
    z_mat: np.ndarray,
    x_labels: list[str],
    y_labels: list[str],
    text_mat: list[list[str]],
    x_title: str,
    y_title: str,
    colorscale: list,
    hover_tpl: str,
    height: int = 420,
    showscale: bool = False,
    colorbar_title: str = "",
    reverse_y: bool = True,
) -> go.Figure:
    """
    Membuat heatmap Plotly dengan anotasi teks otomatis kontras
    (putih di sel gelap, hijau gelap di sel terang) dan label horizontal anti-tabrakan.
    """
    z_min = float(np.nanmin(z_mat))
    z_max = float(np.nanmax(z_mat))
    span = z_max - z_min if z_max > z_min else 1.0

    fig = go.Figure(
        data=go.Heatmap(
            z=z_mat,
            x=x_labels,
            y=y_labels,
            colorscale=colorscale,
            showscale=showscale,
            colorbar=dict(title=colorbar_title, tickfont=dict(size=13)) if showscale else None,
            hovertemplate=hover_tpl,
        )
    )

    annotations = []
    for r_idx, y_lbl in enumerate(y_labels):
        for c_idx, x_lbl in enumerate(x_labels):
            val = float(z_mat[r_idx, c_idx])
            norm = (val - z_min) / span
            txt_color = "#FFFFFF" if norm >= 0.48 else WARNA_GELAP
            annotations.append(
                dict(
                    x=x_lbl,
                    y=y_lbl,
                    text=text_mat[r_idx][c_idx],
                    showarrow=False,
                    font=dict(size=15, color=txt_color, family="'Open Sans', sans-serif"),
                )
            )

    fig.update_layout(
        annotations=annotations,
        xaxis_title=x_title,
        yaxis_title=y_title,
        yaxis_autorange="reversed" if reverse_y else True,
    )
    apply_plotly_theme(fig, height=height, margin_b=62, margin_t=20, legend_bottom=False)
    fig.update_xaxes(tickangle=0, tickfont=dict(size=14, color=WARNA_GELAP))
    fig.update_yaxes(tickfont=dict(size=14, color=WARNA_GELAP))
    return fig


def urutan_ordinal_matrix(mat: np.ndarray, kelas_asal: list[str]) -> np.ndarray:
    """Memastikan matriks 3x3 tersusun dalam urutan ordinal: Cerah, Hujan Ringan-Sedang, Hujan Lebat."""
    if kelas_asal == URUTAN_KELAS:
        return mat
    idx_map = [kelas_asal.index(k) for k in URUTAN_KELAS]
    return mat[np.ix_(idx_map, idx_map)]


def _susun_df_px(df_oof_src: pd.DataFrame) -> pd.DataFrame:
    """Menyusun ringkasan kelas dominan dan frekuensi hujan lebat per piksel KAMAJAYA."""
    return (
        df_oof_src.groupby(["XLONG", "XLAT"], as_index=False)
        .agg(
            Dominan=("AKTUAL", lambda s: s.mode().iloc[0]),
            Hari_Lebat=("AKTUAL", lambda s: int((s == "Hujan Lebat").sum())),
            Suhu_Rata=("T2_Celcius", "mean"),
            RH_Rata=("RH2", "mean"),
        )
    )


@st.cache_data(show_spinner=False)
def buat_pdf_peta_harian_cached(tgl_pilih: str, interpretasi_teks: str) -> bytes:
    """Membangun dan men-cache PDF halaman Peta Harian per tanggal terpilih."""
    hasil = muat_semua_hasil()
    return pdf_export.bangun_pdf_peta_harian(
        meta=hasil["meta"],
        df_oof=hasil["oof"],
        tgl_pilih=tgl_pilih,
        geojson_data=muat_geojson_jateng(),
        interpretasi_teks=interpretasi_teks,
    )


@st.cache_data(show_spinner=False)
def buat_pdf_data_distribusi_cached(
    pilih_kelas_tuple: tuple[str, ...],
    interpretasi_dist: str,
    interpretasi_peta: str,
) -> bytes:
    """Membangun dan men-cache PDF halaman Data & Distribusi Kelas."""
    hasil = muat_semua_hasil()
    meta_loc = hasil["meta"]
    df_dist_loc = pd.DataFrame(meta_loc["distribusi_kelas"])
    df_dist_loc["Urut"] = df_dist_loc["kelas"].map({k: i for i, k in enumerate(URUTAN_KELAS)})
    df_dist_loc = df_dist_loc.sort_values("Urut").reset_index(drop=True)

    df_raw_loc = muat_dataset_bersih(tuple(meta_loc["fitur"]))
    kolom_tampil = ["XTIME"] + meta_loc["fitur"] + ["LABEL_CUACA"]
    if "TOTAL_HUJAN_MM" in df_raw_loc.columns:
        kolom_tampil.insert(-1, "TOTAL_HUJAN_MM")
    filter_kls = list(pilih_kelas_tuple) if pilih_kelas_tuple else URUTAN_KELAS
    df_10 = df_raw_loc[df_raw_loc["LABEL_CUACA"].isin(filter_kls)][kolom_tampil].head(10).copy()
    df_10["XTIME"] = df_10["XTIME"].dt.strftime("%Y-%m-%d")

    df_px_loc = _susun_df_px(hasil["oof"])
    return pdf_export.bangun_pdf_data_distribusi(
        meta=meta_loc,
        df_dist=df_dist_loc,
        df_contoh_10=df_10,
        df_px=df_px_loc,
        geojson_data=muat_geojson_jateng(),
        interpretasi_dist=interpretasi_dist,
        interpretasi_peta=interpretasi_peta,
    )


@st.cache_data(show_spinner=False)
def buat_pdf_confusion_matrix_cached(
    skema_pilih: str,
    algo_pilih: str,
    ket_dinamis: str,
    interpretasi_cm: str,
    interpretasi_cmp: str,
) -> bytes:
    """Membangun dan men-cache PDF halaman Confusion Matrix per skema dan algoritma."""
    hasil = muat_semua_hasil()
    meta_loc = hasil["meta"]
    cm_loc = hasil["cm"]
    cr_loc = hasil["cr"]
    by_skema_cm = cm_loc.get("by_skema", {meta_loc["skema_utama"]: cm_loc["matrices"]})
    by_skema_cr = cr_loc.get("by_skema", {meta_loc["skema_utama"]: cr_loc})

    mat_raw = np.array(by_skema_cm[skema_pilih][algo_pilih])
    mat_ord = urutan_ordinal_matrix(mat_raw, cm_loc["kelas"])
    cr_dict = by_skema_cr[skema_pilih][algo_pilih]
    df_cmp_4skema = _susun_df_cmp_skema(meta_loc["daftar_skema"], by_skema_cr, algo_pilih)

    return pdf_export.bangun_pdf_confusion_matrix(
        meta=meta_loc,
        skema_pilih=skema_pilih,
        algo_pilih=algo_pilih,
        mat_ord=mat_ord,
        cr_dict=cr_dict,
        df_cmp_4skema=df_cmp_4skema,
        ket_dinamis=ket_dinamis,
        interpretasi_cm=interpretasi_cm,
        interpretasi_cmp=interpretasi_cmp,
    )


@st.cache_data(show_spinner=False)
def buat_pdf_feature_importance_cached(interpretasi_teks: str) -> bytes:
    """Membangun dan men-cache PDF halaman Feature Importance."""
    hasil = muat_semua_hasil()
    return pdf_export.bangun_pdf_feature_importance(
        meta=hasil["meta"],
        df_imp=hasil["importance"],
        interpretasi_teks=interpretasi_teks,
    )


@st.cache_data(show_spinner=False)
def buat_pdf_analisis_tambahan_cached(
    interpretasi_ablasi: str,
    interpretasi_bulan: str,
) -> bytes:
    """Membangun dan men-cache PDF halaman Analisis Tambahan."""
    hasil = muat_semua_hasil()
    df_ring = hasil["ringkasan"]
    rf_row_loc = df_ring[df_ring["Algoritma"] == "Random Forest"].iloc[0]
    return pdf_export.bangun_pdf_analisis_tambahan(
        meta=hasil["meta"],
        rf_row=rf_row_loc,
        ablasi=hasil["ablasi"],
        df_bulan=hasil["per_bulan"],
        interpretasi_ablasi=interpretasi_ablasi,
        interpretasi_bulan=interpretasi_bulan,
    )


# =====================================================================
# SUNTIKKAN CSS & PERIKSA BERKAS
# =====================================================================
inject_css()

hilang, data_ada = periksa_kelengkapan_berkas()
if not data_ada or hilang:
    render_page_header("Dashboard Hasil Penelitian Klasifikasi Curah Hujan")
    if not data_ada:
        st.error(
            f"Berkas dataset tidak ditemukan di `{DATA_PATH}`. "
            "Pastikan file `Dataset_Cuaca_Jateng_242Hari_6Fitur.csv` berada di dalam folder `data/`."
        )
    if hilang:
        st.warning(
            "Berkas hasil eksperimen di folder `results/` belum tersedia atau belum lengkap "
            f"({len(hilang)} berkas belum ada: `{', '.join(hilang[:5])}`"
            f"{'...' if len(hilang) > 5 else ''})."
        )
        st.info(
            "Silakan jalankan skrip pra-komputasi terlebih dahulu di terminal/Command Prompt "
            "dari folder proyek ini:"
        )
        st.code("python precompute.py", language="bash")
        st.caption(
            "Untuk uji coba cepat (tanpa sensitivitas & permutation importance), jalankan: `python precompute.py --cepat`"
        )
    st.stop()

# Muat seluruh hasil precomputed
H = muat_semua_hasil()
meta = H["meta"]
df_ringkasan = H["ringkasan"]
df_skor_fold = H["skor_fold"]
wilcoxon_data = H["wilcoxon"]
df_skema = H["perbandingan_skema"]
df_sens = H["sensitivitas"]
uji_acak = H["uji_acak"]
cm_data = H["cm"]
cr_data = H["cr"]
df_imp = H["importance"]
ablasi = H["ablasi"]
df_bulan = H["per_bulan"]
fold1 = H["fold1"]
df_oof = H["oof"]
geojson_jateng = muat_geojson_jateng()

rf_row = df_ringkasan[df_ringkasan["Algoritma"] == "Random Forest"].iloc[0]
lr_row = df_ringkasan[df_ringkasan["Algoritma"] == "Logistic Regression"].iloc[0]
gnb_row = df_ringkasan[df_ringkasan["Algoritma"] == "Gaussian Naive Bayes"].iloc[0]

# =====================================================================
# NAVIGASI SIDEBAR (TANPA EMOJI, TANPA KOTAK PUTIH, SINKRON QUERY PARAMS)
# =====================================================================
def _pilih_halaman(target_slug: str) -> None:
    """Callback tombol navigasi sidebar untuk memperbarui parameter URL."""
    st.query_params["halaman"] = target_slug


qp_raw = st.query_params.get("halaman", "beranda")
slug_aktif = qp_raw[0] if isinstance(qp_raw, list) else qp_raw
if slug_aktif not in SLUG_TO_NAMA:
    slug_aktif = "beranda"
if st.query_params.get("halaman") != slug_aktif:
    st.query_params["halaman"] = slug_aktif

logo_svg_markup = (
    LOGO_SVG_PATH.read_text(encoding="utf-8")
    if LOGO_SVG_PATH.exists()
    else '<svg width="38" height="38" viewBox="0 0 64 64"><circle cx="32" cy="32" r="30" fill="#1F7A4A"/></svg>'
)
logo_svg_markup = logo_svg_markup.replace('width="64"', 'width="38"').replace('height="64"', 'height="38"')

with st.sidebar:
    st.markdown(
        f"""
        <div class="sidebar-brand">
            <div style="flex-shrink:0; display:flex; align-items:center;">{logo_svg_markup}</div>
            <div>
                <div class="sidebar-brand-title">Klasifikasi Curah Hujan</div>
                <div class="sidebar-brand-sub">KAMAJAYA BRIN</div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    for nama_grup, items in MENU_GRUP:
        st.markdown(f'<div class="nav-group-label">{nama_grup}</div>', unsafe_allow_html=True)
        for slug, label_pendek, _ in items:
            is_active = slug == slug_aktif
            st.button(
                label_pendek,
                key=f"nav_{slug}",
                type="primary" if is_active else "secondary",
                width="stretch",
                on_click=_pilih_halaman,
                args=(slug,),
            )

    st.markdown(
        f"""
        <div class="sidebar-footer">
            <div class="sidebar-footer-row">
                <span class="sidebar-footer-lbl">Dataset: </span>
                <span class="sidebar-footer-val">{fmt_int(meta['total_baris'])} baris ({fmt_int(meta['jumlah_piksel'])} × {fmt_int(meta['jumlah_hari'])})</span>
            </div>
            <div class="sidebar-footer-row">
                <span class="sidebar-footer-lbl">Validasi: </span>
                <span class="sidebar-footer-val">Stratified {fmt_int(meta['k_folds'])}-Fold CV</span>
            </div>
            <div class="sidebar-footer-row">
                <span class="sidebar-footer-lbl">Skema: </span>
                <span class="sidebar-footer-val">{meta['skema_utama']}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    if meta.get("mode_cepat"):
        st.warning("Hasil dibuat dengan `--cepat`. Jalankan `python precompute.py` penuh untuk data lengkap.")

halaman_aktif = SLUG_TO_NAMA[slug_aktif]


# =====================================================================
# 1. BERANDA
# =====================================================================
if slug_aktif == "beranda":
    render_page_header("Beranda", f"{meta['skema_utama']} (Hanya Data Latih)")

    w_rf_lr = next(
        w for w in wilcoxon_data["antar_algoritma"]
        if w["algoritma_a"] == "Random Forest" and w["algoritma_b"] == "Logistic Regression"
    )
    w_rf_smote = next(
        w for w in wilcoxon_data["rf_antar_skema"] if w["skema_pembanding"] == "SMOTE saja"
    )
    w_rf_adasyn = next(
        w for w in wilcoxon_data["rf_antar_skema"] if w["skema_pembanding"] == "ADASYN saja"
    )
    w_rf_none = next(
        w for w in wilcoxon_data["rf_antar_skema"] if w["skema_pembanding"] == "Tanpa penyeimbang"
    )

    col_main, col_side = st.columns([2.05, 1.0], gap="large")

    with col_main:
        with st.container(border=True):
            st.markdown(
                f"""
                <div class="welcome-wrap">
                    <div style="flex: 1;">
                        <div class="welcome-title">{meta['judul']}</div>
                        <p class="welcome-desc">
                            Evaluasi komparatif tiga algoritma pembelajaran mesin untuk klasifikasi tiga kelas curah hujan harian BMKG
                            pada kondisi data timpang menggunakan penyeimbangan bertahap <b>{meta['skema_utama']}</b> di dalam pipeline validasi.
                        </p>
                        <div class="welcome-meta">
                            <span class="meta-chip">{fmt_int(meta['total_baris'])} baris valid</span>
                            <span class="meta-chip">{fmt_int(meta['jumlah_piksel'])} piksel Jawa Tengah</span>
                            <span class="meta-chip">{fmt_int(meta['jumlah_hari'])} hari ({meta['tanggal_mulai']} s.d. {meta['tanggal_akhir']})</span>
                            <span class="meta-chip">Stratified {fmt_int(meta['k_folds'])}-Fold CV</span>
                        </div>
                    </div>
                    <div class="welcome-svg" style="flex-shrink: 0;">
                        <svg width="142" height="118" viewBox="0 0 142 118" fill="none" aria-hidden="true">
                            <rect x="6" y="8" width="130" height="102" rx="20" fill="{WARNA_LATAR}" stroke="#CFE8D8"/>
                            <path d="M44 56C35.7 56 29 49.3 29 41C29 33.4 34.7 27.1 42.1 26.1C45 16.8 53.7 10 64 10C76.7 10 87 20.3 87 33C87 33.5 87 34.1 86.9 34.6C94.2 35.8 99.8 42.1 99.8 49.8C99.8 53.3 97 56 93.5 56H44Z" fill="{WARNA_MUDA}" stroke="{WARNA_UTAMA}" stroke-width="2.5"/>
                            <rect x="34" y="68" width="14" height="26" rx="5" fill="{WARNA_UTAMA}"/>
                            <rect x="54" y="74" width="14" height="20" rx="5" fill="{WARNA_BIRU}"/>
                            <rect x="74" y="64" width="14" height="30" rx="5" fill="{WARNA_AKSEN}"/>
                            <rect x="94" y="78" width="14" height="16" rx="5" fill="{WARNA_SEDANG}"/>
                        </svg>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        c_perf, c_rings = st.columns([1.1, 1.0], gap="large")
        with c_perf:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px;">
                        <h2 class="section-title" style="margin:0;">Performa Model</h2>
                        <span class="meta-chip">{meta['skema_utama']}</span>
                    </div>
                    <div style="display:flex; align-items:baseline; gap:12px; margin-bottom:6px;">
                        <span class="perf-big-num">{fmt_id(rf_row['F1_macro_mean'], 2, '%')}</span>
                        <span class="perf-sub">F1 Macro Random Forest<br>(± {fmt_id(rf_row['F1_macro_std'], 2)}%)</span>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                df_perf_bar = df_ringkasan.copy()
                df_perf_bar["Nama_Pendek"] = df_perf_bar["Algoritma"].replace(
                    {
                        "Random Forest": "RF",
                        "Logistic Regression": "LR",
                        "Gaussian Naive Bayes": "GNB",
                    }
                )
                df_perf_bar["Selisih_Acc"] = (df_perf_bar["Accuracy_mean"] - df_perf_bar["F1_macro_mean"]).clip(lower=0)

                fig_perf = go.Figure()
                fig_perf.add_trace(
                    go.Bar(
                        name="F1 Macro (%)",
                        x=df_perf_bar["Nama_Pendek"],
                        y=df_perf_bar["F1_macro_mean"],
                        marker_color=WARNA_UTAMA,
                        text=[fmt_id(v, 1, "%") for v in df_perf_bar["F1_macro_mean"]],
                        textposition="inside",
                        textfont=dict(size=13.5, color="#FFFFFF"),
                        customdata=df_perf_bar["Algoritma"],
                        hovertemplate="<b>%{customdata}</b><br>F1 Macro: %{text}<extra></extra>",
                    )
                )
                fig_perf.add_trace(
                    go.Bar(
                        name="Akurasi Total (%)",
                        x=df_perf_bar["Nama_Pendek"],
                        y=df_perf_bar["Selisih_Acc"],
                        marker_color="#A8DFBE",
                        text=[fmt_id(v, 1, "%") for v in df_perf_bar["Accuracy_mean"]],
                        textposition="outside",
                        textfont=dict(size=13.5, color=WARNA_GELAP),
                        customdata=np.column_stack([df_perf_bar["Algoritma"], df_perf_bar["Accuracy_mean"]]),
                        hovertemplate="<b>%{customdata[0]}</b><br>Akurasi: %{customdata[1]:.2f}%<extra></extra>",
                    )
                )
                fig_perf.update_layout(
                    barmode="stack",
                    yaxis_title="Skor (%)",
                    yaxis_range=[0, max(df_perf_bar["Accuracy_mean"]) * 1.24],
                )
                apply_plotly_theme(fig_perf, height=295, margin_b=76, margin_t=14)
                fig_perf.update_xaxes(tickangle=0)
                st.plotly_chart(fig_perf, width="stretch")

        with c_rings:
            with st.container(border=True):
                st.markdown(
                    f"""
                    <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:6px;">
                        <h2 class="section-title" style="margin:0;">Metrik Utama RF</h2>
                        <span class="meta-chip">10-Fold CV</span>
                    </div>
                    <div class="ring-grid">
                        {svg_ring_gauge(rf_row['Accuracy_mean'], 'Akurasi RF', WARNA_UTAMA, f"± {fmt_id(rf_row['Accuracy_std'], 2)}%")}
                        {svg_ring_gauge(rf_row['F1_macro_mean'], 'F1 Macro RF', WARNA_SEDANG, f"± {fmt_id(rf_row['F1_macro_std'], 2)}%")}
                        {svg_ring_gauge(rf_row['Recall_Hujan_Lebat_mean'], 'Recall Lebat', WARNA_AKSEN, f"± {fmt_id(rf_row['Recall_Hujan_Lebat_std'], 2)}%")}
                        {svg_ring_gauge(rf_row['Presisi_Hujan_Lebat_pct_mean'], 'Presisi Lebat', WARNA_UTAMA, 'Kelas >50 mm')}
                        {svg_ring_gauge(meta['baseline_akurasi_pct'], 'Baseline Kelas', WARNA_BIRU, meta['baseline_kelas'])}
                        {svg_ring_gauge(uji_acak['f1_macro_rf_pct'], 'Uji Label Acak', '#6C8E7D', 'Kontrol kebocoran')}
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

        with st.container(border=True):
            render_section_title("Ringkasan Cakupan & Tim Penelitian")
            rc1, rc2 = st.columns(2)
            with rc1:
                st.markdown(
                    f"""
                    <div class="event-item" style="margin-bottom:0;">
                        <div class="event-num">{inline_svg_icon('database', WARNA_UTAMA, 17)}</div>
                        <div>
                            <div class="event-title">Data Luaran KAMAJAYA BRIN</div>
                            <p class="event-body">{fmt_int(meta['total_baris'])} baris bersih · {fmt_int(meta['jumlah_piksel'])} piksel · {fmt_int(meta['jumlah_hari'])} hari · 6 fitur input</p>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            with rc2:
                st.markdown(
                    f"""
                    <div class="event-item" style="margin-bottom:0;">
                        <div class="event-num">{inline_svg_icon('award', WARNA_UTAMA, 17)}</div>
                        <div>
                            <div class="event-title">Revalina Fidiya Anugrah (H1D023011)</div>
                            <p class="event-body">Pembimbing: Ir. Swahesti Puspita Rahayu, S.Kom., M.T. & Moeng Sakmar, S.Kom., M.Kom.</p>
                        </div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

    with col_side:
        with st.container(border=True):
            st.markdown(
                """
                <div style="display:flex; flex-wrap:wrap; justify-content:space-between; align-items:center; gap:8px; margin-bottom:10px;">
                    <h2 class="section-title" style="margin:0;">Temuan Kunci</h2>
                    <span class="meta-chip">3 Poin</span>
                </div>
                """,
                unsafe_allow_html=True,
            )
            st.markdown(
                f"""
                <div class="event-item highlight">
                    <div class="event-num">1</div>
                    <div>
                        <div class="event-title">Random Forest Unggul Signifikan</div>
                        <p class="event-body">Pada skema <b>{meta['skema_utama']}</b>, F1 macro RF mencapai <b>{fmt_id(rf_row['F1_macro_mean'], 2, '%')}</b>
                        (akurasi <b>{fmt_id(rf_row['Accuracy_mean'], 2, '%')}</b>), unggul atas Logistic Regression
                        (<b>{fmt_id(lr_row['F1_macro_mean'], 2, '%')}</b>; selisih <b>{fmt_id(w_rf_lr['selisih_poin'], 2, ' poin', signed=True)}</b>,
                        <i>p</i> = <b>{fmt_id(w_rf_lr['p_value'], 4)}</b>) dan Gaussian Naive Bayes (<b>{fmt_id(gnb_row['F1_macro_mean'], 2, '%')}</b>).</p>
                    </div>
                </div>
                <div class="event-item">
                    <div class="event-num">2</div>
                    <div>
                        <div class="event-title">Efek Penyeimbangan Bertahap</div>
                        <p class="event-body">Skema <b>{meta['skema_utama']}</b> berbeda <b>{fmt_id(w_rf_none['selisih_poin'], 2, ' poin', signed=True)}</b>
                        terhadap tanpa penyeimbang (<i>p</i> = <b>{fmt_id(w_rf_none['p_value'], 4)}</b>), namun belum signifikan dibanding
                        SMOTE saja (<i>p</i> = <b>{fmt_id(w_rf_smote['p_value'], 4)}</b>) maupun ADASYN saja (<i>p</i> = <b>{fmt_id(w_rf_adasyn['p_value'], 4)}</b>).</p>
                    </div>
                </div>
                <div class="event-item" style="margin-bottom:0;">
                    <div class="event-num">3</div>
                    <div>
                        <div class="event-title">Koordinat & Tantangan Hujan Lebat</div>
                        <p class="event-body">Penghapusan <i>XLONG</i> dan <i>XLAT</i> menurunkan akurasi RF dari
                        <b>{fmt_id(rf_row['Accuracy_mean'], 2, '%')}</b> ke <b>{fmt_id(ablasi['Accuracy_mean'], 2, '%')}</b>.
                        Recall <i>Hujan Lebat</i> RF baru <b>{fmt_id(rf_row['Recall_Hujan_Lebat_mean'], 2, '%')}</b>
                        (presisi <b>{fmt_id(rf_row['Presisi_Hujan_Lebat_pct_mean'], 2, '%')}</b>).</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with st.container(border=True):
            render_section_title("Validasi Uji Kebocoran")
            st.markdown(
                f"""
                <div class="event-item" style="margin-bottom:10px;">
                    <div class="event-num">{inline_svg_icon('check', WARNA_UTAMA, 17)}</div>
                    <div>
                        <div class="event-title">Uji Label Acak ({meta['skema_utama']})</div>
                        <p class="event-body">F1 macro RF turun ke <b>{fmt_id(uji_acak['f1_macro_rf_pct'], 2, '%')}</b>, memastikan pipeline bebas kebocoran data latih-uji.</p>
                    </div>
                </div>
                <div class="event-item" style="margin-bottom:0;">
                    <div class="event-num">{inline_svg_icon('repeat', WARNA_UTAMA, 17)}</div>
                    <div>
                        <div class="event-title">Data Latih Fold 1 (Hujan Lebat)</div>
                        <p class="event-body">Bertambah dari <b>{fmt_int(fold1['tahapan'][0]['Hujan Lebat'])}</b> → <b>{fmt_int(fold1['tahapan'][1]['Hujan Lebat'])}</b> (SMOTE) → <b>{fmt_int(fold1['tahapan'][2]['Hujan Lebat'])}</b> (ADASYN).</p>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# =====================================================================
# 2. DATA & DISTRIBUSI KELAS
# =====================================================================
elif slug_aktif == "data":
    dl_slot_data = render_page_header_dengan_pdf("Data & Distribusi Kelas")
    st.caption(
        f"Dataset bersih berisi {fmt_int(meta['total_baris'])} baris (dari {fmt_int(meta['total_baris_mentah'])} "
        f"baris awal setelah membuang label 'Tidak Terdefinisi') pada {fmt_int(meta['jumlah_piksel'])} piksel "
        f"selama {fmt_int(meta['jumlah_hari'])} hari."
    )

    df_dist = pd.DataFrame(meta["distribusi_kelas"])
    df_dist["Urut"] = df_dist["kelas"].map({k: i for i, k in enumerate(URUTAN_KELAS)})
    df_dist = df_dist.sort_values("Urut").reset_index(drop=True)

    cols = st.columns(4)
    for i, row in df_dist.iterrows():
        with cols[i]:
            st.metric(
                row["kelas"],
                fmt_int(row["jumlah"]),
                delta=f"{fmt_id(row['persentase'], 2, '%')} — {DESKRIPSI_KELAS_BMKG[row['kelas']]}",
                delta_color="off",
            )
    with cols[3]:
        st.metric(
            f"Baseline ({meta['baseline_kelas']})",
            fmt_id(meta["baseline_akurasi_pct"], 2, "%"),
            delta="Akurasi tebakan kelas terbanyak",
            delta_color="off",
        )

    with st.container(border=True):
        render_section_title("Proporsi Tiga Kelas Curah Hujan Harian BMKG")
        fig_dist = go.Figure()
        for _, row in df_dist.iterrows():
            kls = row["kelas"]
            fig_dist.add_trace(
                go.Bar(
                    x=[kls],
                    y=[row["persentase"]],
                    text=[f"{fmt_int(row['jumlah'])} ({fmt_id(row['persentase'], 2, '%')})"],
                    textposition="outside",
                    textfont=dict(size=14, color=WARNA_GELAP),
                    marker_color=WARNA_KELAS[kls],
                    name=kls,
                    hovertemplate=(
                        f"<b>{kls}</b><br>"
                        f"Jumlah: {fmt_int(row['jumlah'])} baris<br>"
                        f"Proporsi: {fmt_id(row['persentase'], 2, '%')}<extra></extra>"
                    ),
                )
            )
        fig_dist.add_hline(
            y=meta["baseline_akurasi_pct"],
            line_dash="dash",
            line_color=WARNA_GELAP,
            annotation_text=f"Baseline Mayoritas: {fmt_id(meta['baseline_akurasi_pct'], 2, '%')}",
            annotation_position="top right",
            annotation_font=dict(size=14, color=WARNA_GELAP),
        )
        fig_dist.update_layout(
            yaxis_title="Persentase Data (%)",
            xaxis_title="Kelas Cuaca (Urutan Ordinal)",
            yaxis_range=[0, max(df_dist["persentase"]) * 1.2],
            showlegend=False,
        )
        apply_plotly_theme(fig_dist, height=400, margin_b=52, legend_bottom=False)
        st.plotly_chart(fig_dist, width="stretch")

        lebat_row = df_dist[df_dist["kelas"] == "Hujan Lebat"].iloc[0]
        interp_dist_teks = (
            f"Distribusi kelas pada dataset mentah sangat timpang karena kelas Hujan Lebat hanya mencakup "
            f"{fmt_id(lebat_row['persentase'], 2, '%')} ({fmt_int(lebat_row['jumlah'])} baris), sementara tebakan konstan "
            f"kelas terbanyak ({meta['baseline_kelas']}) sudah menghasilkan baseline akurasi {fmt_id(meta['baseline_akurasi_pct'], 2, '%')}."
        )
        render_interp(interp_dist_teks)

    render_section_title("Contoh Data Input & Label")
    df_raw_clean = muat_dataset_bersih(tuple(meta["fitur"]))
    c_f1, c_f2 = st.columns([2, 1])
    with c_f1:
        pilih_kelas_tbl = st.multiselect(
            "Filter kelas contoh data:",
            URUTAN_KELAS,
            default=URUTAN_KELAS,
        )
    with c_f2:
        jumlah_baris_tbl = st.slider("Jumlah baris ditampilkan:", min_value=5, max_value=30, value=10, step=5)
    kolom_tampil = ["XTIME"] + meta["fitur"] + ["LABEL_CUACA"]
    if "TOTAL_HUJAN_MM" in df_raw_clean.columns:
        kolom_tampil.insert(-1, "TOTAL_HUJAN_MM")
    sub_tbl = df_raw_clean[df_raw_clean["LABEL_CUACA"].isin(pilih_kelas_tbl)][kolom_tampil].head(jumlah_baris_tbl).copy()
    sub_tbl["XTIME"] = sub_tbl["XTIME"].dt.strftime("%Y-%m-%d")
    st.dataframe(sub_tbl, width="stretch", hide_index=True)

    with st.container(border=True):
        render_section_title(f"Sebaran {fmt_int(meta['jumlah_piksel'])} Piksel Daratan Jawa Tengah")
        style_peta = st.selectbox("Gaya peta latar (tanpa token):", ["carto-positron", "open-street-map"], key="style_peta_dist")
        df_px = _susun_df_px(df_oof)
        df_px["Suhu Rata-rata (°C)"] = df_px["Suhu_Rata"].map(lambda v: fmt_id(v, 2))
        df_px["RH2 Rata-rata (%)"] = df_px["RH_Rata"].map(lambda v: fmt_id(v, 2))
        df_px["Frekuensi Hujan Lebat (hari)"] = df_px["Hari_Lebat"].map(fmt_int)
        fig_px = buat_peta_titik(
            df_px,
            kolom_warna="Dominan",
            map_style=style_peta,
            geojson_data=geojson_jateng,
            hover_cols=["Suhu Rata-rata (°C)", "RH2 Rata-rata (%)", "Frekuensi Hujan Lebat (hari)"],
            height=450,
        )
        st.plotly_chart(fig_px, width="stretch")
        interp_peta_teks = (
            f"Sebanyak {fmt_int(len(df_px))} piksel grid KAMAJAYA tersebar di daratan Jawa Tengah dengan kelas dominan harian "
            "berupa Hujan Ringan-Sedang dan Cerah."
        )
        render_interp(interp_peta_teks)

    pdf_bytes_data = buat_pdf_data_distribusi_cached(
        tuple(pilih_kelas_tbl),
        interp_dist_teks,
        interp_peta_teks,
    )
    dl_slot_data.download_button(
        label="Unduh PDF",
        data=pdf_bytes_data,
        file_name="data-distribusi-kelas.pdf",
        mime="application/pdf",
        icon=":material/download:",
        key="btn_pdf_data",
    )


# =====================================================================
# 3. PETA HARIAN
# =====================================================================
elif slug_aktif == "peta-harian":
    dl_slot_peta = render_page_header_dengan_pdf("Peta Harian: Aktual vs Hasil Klasifikasi", meta["skema_utama"])
    render_skema_banner(
        meta["skema_utama"],
        f"Hasil klasifikasi out-of-fold Random Forest dengan penyeimbangan hanya pada data latih tiap fold (Stratified {fmt_int(meta['k_folds'])}-Fold CV).",
    )

    daftar_tgl = sorted(df_oof["XTIME"].dt.strftime("%Y-%m-%d").unique())
    ringkas_tgl = (
        df_oof.assign(TGL=df_oof["XTIME"].dt.strftime("%Y-%m-%d"))
        .groupby("TGL", as_index=False)
        .agg(lebat_aktual=("AKTUAL", lambda s: int((s == "Hujan Lebat").sum())))
    )
    tgl_lebat_terbanyak = ringkas_tgl.sort_values("lebat_aktual", ascending=False).iloc[0]["TGL"]

    c_ctrl1, c_ctrl2 = st.columns([2, 1])
    with c_ctrl1:
        tgl_pilih = st.select_slider(
            "Pilih tanggal pengamatan:",
            options=daftar_tgl,
            value=tgl_lebat_terbanyak,
        )
    with c_ctrl2:
        style_harian = st.selectbox(
            "Gaya peta (tanpa token):",
            ["carto-positron", "open-street-map"],
            key="style_peta_harian",
        )

    sub_hari = df_oof[df_oof["XTIME"].dt.strftime("%Y-%m-%d") == tgl_pilih].copy()
    sub_hari["Suhu (°C)"] = sub_hari["T2_Celcius"].map(lambda v: fmt_id(v, 2))
    sub_hari["RH2 (%)"] = sub_hari["RH2"].map(lambda v: fmt_id(v, 2))
    sub_hari["U10 / V10 (m/s)"] = sub_hari.apply(lambda r: f"{fmt_id(r['U10'], 2)} / {fmt_id(r['V10'], 2)}", axis=1)

    akr_harian = float((sub_hari["AKTUAL"] == sub_hari["KLASIFIKASI_RF"]).mean() * 100)
    jml_lebat_akt = int((sub_hari["AKTUAL"] == "Hujan Lebat").sum())
    jml_lebat_klf = int((sub_hari["KLASIFIKASI_RF"] == "Hujan Lebat").sum())

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Tanggal Terpilih", tgl_pilih)
    m2.metric("Akurasi Harian RF", fmt_id(akr_harian, 2, "%"))
    m3.metric("Piksel Lebat (Aktual)", fmt_int(jml_lebat_akt))
    m4.metric("Piksel Lebat (Klasifikasi RF)", fmt_int(jml_lebat_klf))

    col_akt, col_klf = st.columns(2, gap="large")
    hover_harian = ["Suhu (°C)", "RH2 (%)", "U10 / V10 (m/s)", "AKTUAL", "KLASIFIKASI_RF"]
    with col_akt:
        with st.container(border=True):
            render_section_title(f"Kelas Aktual — {tgl_pilih}")
            fig_akt = buat_peta_titik(
                sub_hari,
                kolom_warna="AKTUAL",
                map_style=style_harian,
                geojson_data=geojson_jateng,
                hover_cols=hover_harian,
                height=440,
            )
            st.plotly_chart(fig_akt, width="stretch")

    with col_klf:
        with st.container(border=True):
            render_section_title(f"Hasil Klasifikasi RF (OOF) — {tgl_pilih}")
            fig_klf = buat_peta_titik(
                sub_hari,
                kolom_warna="KLASIFIKASI_RF",
                map_style=style_harian,
                geojson_data=geojson_jateng,
                hover_cols=hover_harian,
                height=440,
            )
            st.plotly_chart(fig_klf, width="stretch")

    interp_peta_harian_teks = (
        f"Pada tanggal {tgl_pilih} dengan skema {meta['skema_utama']}, akurasi spasial harian klasifikasi RF mencapai "
        f"{fmt_id(akr_harian, 2, '%')}, dengan {fmt_int(jml_lebat_klf)} piksel terklasifikasi Hujan Lebat dibanding "
        f"{fmt_int(jml_lebat_akt)} piksel aktual."
    )
    render_interp(interp_peta_harian_teks)

    pdf_bytes_peta = buat_pdf_peta_harian_cached(tgl_pilih, interp_peta_harian_teks)
    dl_slot_peta.download_button(
        label="Unduh PDF",
        data=pdf_bytes_peta,
        file_name=f"peta-harian_{tgl_pilih}.pdf",
        mime="application/pdf",
        icon=":material/download:",
        key="btn_pdf_peta_harian",
    )


# =====================================================================
# 4. PIPELINE & PENYEIMBANGAN
# =====================================================================
elif slug_aktif == "pipeline":
    render_page_header("Pipeline & Penyeimbangan Data Bertahap", meta["skema_utama"])
    st.caption(
        f"Penyeimbangan data dijalankan di dalam imblearn.pipeline pada tiap lipatan Stratified "
        f"{fmt_int(meta['k_folds'])}-Fold CV agar data uji tetap murni alami."
    )

    render_section_title("Diagram Alur Metodologi")
    st.markdown(
        f"""
        <div class="pipeline-wrap">
            <div class="pipe-step"><b>1. Data Bersih</b><br>{fmt_int(meta['total_baris'])} baris<br>{fmt_int(len(meta['fitur']))} fitur</div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step"><b>2. Stratified {fmt_int(meta['k_folds'])}-Fold CV</b><br>Data Uji tetap asli<br>(tanpa resampling)</div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step accent"><b>3. Tahap 1: SMOTE</b><br>Hanya Data Latih<br>Rasio r = {fmt_id(meta['rasio_smote'], 1)}</div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step accent"><b>4. Tahap 2: ADASYN</b><br>Hanya Data Latih<br>Strategi minority</div>
            <div class="pipe-arrow">→</div>
            <div class="pipe-step dark"><b>5. Model & Evaluasi</b><br>RF / LR / GNB<br>pada Data Uji asli</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    tahapan_list = fold1["tahapan"]
    df_f1 = pd.DataFrame(tahapan_list)
    lebat_awal = tahapan_list[0]["Hujan Lebat"]
    lebat_smote = tahapan_list[1]["Hujan Lebat"]
    lebat_adasyn = tahapan_list[2]["Hujan Lebat"]

    c_m1, c_m2, c_m3 = st.columns(3)
    c_m1.metric("Hujan Lebat Awal (Fold 1)", fmt_int(lebat_awal))
    c_m2.metric("Setelah SMOTE", fmt_int(lebat_smote), delta=f"+{fmt_int(fold1['sintetis_smote'])} sintetis")
    c_m3.metric("Setelah SMOTE + ADASYN", fmt_int(lebat_adasyn), delta=f"+{fmt_int(fold1['sintetis_adasyn'])} sintetis")

    with st.container(border=True):
        render_section_title("Jumlah Sampel Data Latih Fold 1 Sebelum dan Sesudah Penyeimbangan")
        fig_f1 = go.Figure()
        for kls in URUTAN_KELAS:
            fig_f1.add_trace(
                go.Bar(
                    name=kls,
                    x=df_f1["tahap"],
                    y=df_f1[kls],
                    text=[fmt_int(v) for v in df_f1[kls]],
                    textposition="outside",
                    textfont=dict(size=13.5, color=WARNA_GELAP),
                    marker_color=WARNA_KELAS[kls],
                    hovertemplate=f"<b>{kls}</b><br>%{{x}}: %{{text}} sampel<extra></extra>",
                )
            )
        fig_f1.update_layout(
            barmode="group",
            xaxis_title="Tahap Pipeline",
            yaxis_title="Jumlah Sampel Latih",
            yaxis_range=[0, max(df_f1[URUTAN_KELAS].max()) * 1.2],
        )
        apply_plotly_theme(fig_f1, height=440, margin_b=82, margin_t=20)
        st.plotly_chart(fig_f1, width="stretch")

        df_f1_tampil = pd.DataFrame(
            {
                "Tahap Pipeline": df_f1["tahap"],
                "Cerah": df_f1["Cerah"].map(fmt_int),
                "Hujan Ringan-Sedang": df_f1["Hujan Ringan-Sedang"].map(fmt_int),
                "Hujan Lebat": df_f1["Hujan Lebat"].map(fmt_int),
                "Total Data Latih": df_f1["Total"].map(fmt_int),
            }
        )
        st.dataframe(df_f1_tampil, width="stretch", hide_index=True)

        render_interp(
            f"Pada skema {meta['skema_utama']} di data latih Fold 1, kelas Hujan Lebat bertambah bertahap dari "
            f"{fmt_int(lebat_awal)} menjadi {fmt_int(lebat_smote)} (SMOTE) lalu {fmt_int(lebat_adasyn)} (ADASYN) tanpa mengubah data uji."
        )


# =====================================================================
# 5. PERBANDINGAN ALGORITMA
# =====================================================================
elif slug_aktif == "perbandingan":
    render_page_header("Perbandingan Algoritma", meta["skema_utama"])
    render_skema_banner(
        meta["skema_utama"],
        f"Penyeimbangan hanya pada data latih tiap fold, data uji tetap asli | Stratified {fmt_int(meta['k_folds'])}-Fold CV.",
    )

    render_section_title(f"Ringkasan Metrik Evaluasi ({meta['skema_utama']})")
    df_tbl = pd.DataFrame(
        {
            "Algoritma": df_ringkasan["Algoritma"],
            "Accuracy (%)": [
                fmt_mean_std(r["Accuracy_mean"], r["Accuracy_std"], 2, "%") for _, r in df_ringkasan.iterrows()
            ],
            "Precision Macro (%)": [
                fmt_mean_std(r["Precision_macro_mean"], r["Precision_macro_std"], 2, "%")
                for _, r in df_ringkasan.iterrows()
            ],
            "Recall Macro (%)": [
                fmt_mean_std(r["Recall_macro_mean"], r["Recall_macro_std"], 2, "%")
                for _, r in df_ringkasan.iterrows()
            ],
            "F1 Macro (%)": [
                fmt_mean_std(r["F1_macro_mean"], r["F1_macro_std"], 2, "%") for _, r in df_ringkasan.iterrows()
            ],
            "Recall Hujan Lebat (%)": [
                fmt_mean_std(r["Recall_Hujan_Lebat_mean"], r["Recall_Hujan_Lebat_std"], 2, "%")
                for _, r in df_ringkasan.iterrows()
            ],
            "Presisi Hujan Lebat (%)": [
                fmt_id(r["Presisi_Hujan_Lebat_pct_mean"], 2, "%") for _, r in df_ringkasan.iterrows()
            ],
        }
    )
    st.dataframe(df_tbl, width="stretch", hide_index=True)

    with st.container(border=True):
        render_section_title(f"Perbandingan Accuracy dan F1 Macro ({meta['skema_utama']})")
        fig_bar = go.Figure()
        for metrik_label, mean_col, std_col, warna in [
            ("Accuracy (%)", "Accuracy_mean", "Accuracy_std", WARNA_UTAMA),
            ("F1 Macro (%)", "F1_macro_mean", "F1_macro_std", WARNA_AKSEN),
        ]:
            fig_bar.add_trace(
                go.Bar(
                    name=metrik_label,
                    x=df_ringkasan["Algoritma"],
                    y=df_ringkasan[mean_col],
                    error_y=dict(type="data", array=df_ringkasan[std_col], visible=True, color=WARNA_GELAP),
                    text=[fmt_id(v, 2, "%") for v in df_ringkasan[mean_col]],
                    textposition="outside",
                    textfont=dict(size=13.5, color=WARNA_GELAP),
                    marker_color=warna,
                    hovertemplate=f"<b>%{{x}}</b><br>{metrik_label}: %{{text}}<extra></extra>",
                )
            )
        fig_bar.update_layout(
            barmode="group",
            yaxis_title="Skor (%)",
            xaxis_title="Algoritma",
            yaxis_range=[0, max(df_ringkasan["Accuracy_mean"] + df_ringkasan["Accuracy_std"]) * 1.2],
        )
        apply_plotly_theme(fig_bar, height=430, margin_b=78)
        st.plotly_chart(fig_bar, width="stretch")

        render_interp(
            f"Pada skema {meta['skema_utama']}, Random Forest meraih akurasi tertinggi ({fmt_id(rf_row['Accuracy_mean'], 2, '%')}) "
            f"sekaligus F1 macro tertinggi ({fmt_id(rf_row['F1_macro_mean'], 2, '%')}) dibanding Logistic Regression dan Gaussian Naive Bayes."
        )

    c_w, c_box = st.columns([0.95, 1.15], gap="large")
    with c_w:
        render_section_title("Uji Wilcoxon Signed-Rank (F1 Macro)")
        df_w = pd.DataFrame(wilcoxon_data["antar_algoritma"])
        df_w_show = pd.DataFrame(
            {
                "Pasangan Algoritma": [f"{r['algoritma_a']} vs {r['algoritma_b']}" for _, r in df_w.iterrows()],
                "Selisih (poin)": [fmt_id(r["selisih_poin"], 2, "", signed=True) for _, r in df_w.iterrows()],
                "Nilai p": [fmt_id(r["p_value"], 4) for _, r in df_w.iterrows()],
                "Status (α = 0,05)": [
                    "Signifikan" if r["signifikan"] else "Belum signifikan" for _, r in df_w.iterrows()
                ],
            }
        )
        st.dataframe(df_w_show, width="stretch", hide_index=True)
        w_rf_lr = next(
            w for w in wilcoxon_data["antar_algoritma"]
            if w["algoritma_a"] == "Random Forest" and w["algoritma_b"] == "Logistic Regression"
        )
        render_interp(
            f"Dengan skema {meta['skema_utama']}, uji Wilcoxon memastikan keunggulan Random Forest atas Logistic Regression "
            f"signifikan sebesar {fmt_id(w_rf_lr['selisih_poin'], 2, ' poin', signed=True)} (p = {fmt_id(w_rf_lr['p_value'], 4)})."
        )

    with c_box:
        with st.container(border=True):
            render_section_title(f"Sebaran Skor Per Fold ({meta['skema_utama']})")
            metrik_box = st.selectbox(
                "Pilih metrik boxplot:",
                ["F1 (macro)", "Accuracy", "Recall Hujan Lebat", "Precision (macro)", "Recall (macro)"],
            )
            fig_box = go.Figure()
            for algo in df_ringkasan["Algoritma"]:
                sub = df_skor_fold[df_skor_fold["Algoritma"] == algo]
                fig_box.add_trace(
                    go.Box(
                        y=sub[metrik_box],
                        name=algo,
                        boxpoints="all",
                        jitter=0.25,
                        pointpos=-1.6,
                        marker_color=WARNA_ALGO[algo],
                        line_color=WARNA_ALGO[algo],
                        customdata=sub["Fold"],
                        hovertemplate=(
                            f"<b>{algo}</b><br>"
                            "Fold %{customdata}<br>"
                            f"{metrik_box}: %{{y:.2f}}%<extra></extra>"
                        ),
                    )
                )
            fig_box.update_layout(
                yaxis_title="Skor (%)",
                xaxis_title="Algoritma",
                showlegend=False,
            )
            apply_plotly_theme(fig_box, height=390, margin_b=52, legend_bottom=False)
            st.plotly_chart(fig_box, width="stretch")


# =====================================================================
# 6. CONFUSION MATRIX & LAPORAN KLASIFIKASI
# =====================================================================
elif slug_aktif == "confusion-matrix":
    daftar_skema = meta["daftar_skema"]
    algos = list(df_ringkasan["Algoritma"])

    if "cm_skema_pilih" not in st.session_state:
        st.session_state["cm_skema_pilih"] = meta["skema_utama"]

    dl_slot_cm = render_page_header_dengan_pdf("Confusion Matrix & Laporan Klasifikasi", st.session_state["cm_skema_pilih"])

    c_sel1, c_sel2 = st.columns(2)
    with c_sel1:
        skema_pilih = st.selectbox(
            "Pilih Skema Penyeimbangan:",
            daftar_skema,
            index=daftar_skema.index(meta["skema_utama"]),
            key="cm_skema_pilih",
        )
    with c_sel2:
        algo_pilih = st.selectbox(
            "Pilih Algoritma:",
            algos,
            index=0,
            key="cm_algo_pilih",
        )

    ket_dinamis = keterangan_skema_teks(skema_pilih, meta["k_folds"])
    render_skema_banner(skema_pilih, f"{algo_pilih} | Skema: {ket_dinamis}")

    tab_cm, tab_cmp = st.tabs(["Confusion Matrix & Laporan", "Bandingkan Skema"])

    with tab_cm:
        by_skema_cm = cm_data.get("by_skema", {meta["skema_utama"]: cm_data["matrices"]})
        by_skema_cr = cr_data.get("by_skema", {meta["skema_utama"]: cr_data})

        mat_raw = np.array(by_skema_cm[skema_pilih][algo_pilih])
        kelas_cm_asal = cm_data["kelas"]
        mat_ord = urutan_ordinal_matrix(mat_raw, kelas_cm_asal)
        label_pendek = [LABEL_PENDEK_KELAS[k] for k in URUTAN_KELAS]
        text_mat = [[fmt_int(v) for v in row] for row in mat_ord]

        with st.container(border=True):
            render_section_title(f"Confusion Matrix — {algo_pilih} (Skema: {skema_pilih})")
            fig_cm = buat_heatmap_kontras(
                z_mat=mat_ord,
                x_labels=label_pendek,
                y_labels=label_pendek,
                text_mat=text_mat,
                x_title="Kelas Hasil Klasifikasi",
                y_title="Kelas Aktual",
                colorscale=[[0.0, "#EFF8F2"], [0.45, "#67B98B"], [1.0, WARNA_GELAP]],
                hover_tpl="Kelas Aktual: %{y}<br>Kelas Hasil Klasifikasi: %{x}<br>Jumlah: %{text}<extra></extra>",
                height=420,
                showscale=True,
                colorbar_title="Jumlah",
                reverse_y=True,
            )
            st.plotly_chart(fig_cm, width="stretch")

        render_section_title(f"{algo_pilih} | Skema: {ket_dinamis}")
        cr = by_skema_cr[skema_pilih][algo_pilih]
        rows_cr = []
        for kls in URUTAN_KELAS:
            item = cr[kls]
            rows_cr.append(
                {
                    "Kelas / Ringkasan": kls,
                    "Presisi (%)": fmt_id(item["precision"] * 100, 2, "%"),
                    "Recall (%)": fmt_id(item["recall"] * 100, 2, "%"),
                    "F1-Score (%)": fmt_id(item["f1-score"] * 100, 2, "%"),
                    "Jumlah Data (Support)": fmt_int(item["support"]),
                }
            )
        for ringkas_key, label_tampil in [("macro avg", "Rata-rata Macro"), ("weighted avg", "Rata-rata Weighted")]:
            item = cr[ringkas_key]
            rows_cr.append(
                {
                    "Kelas / Ringkasan": label_tampil,
                    "Presisi (%)": fmt_id(item["precision"] * 100, 2, "%"),
                    "Recall (%)": fmt_id(item["recall"] * 100, 2, "%"),
                    "F1-Score (%)": fmt_id(item["f1-score"] * 100, 2, "%"),
                    "Jumlah Data (Support)": fmt_int(item["support"]),
                }
            )
        st.dataframe(pd.DataFrame(rows_cr), width="stretch", hide_index=True)

        cr_lebat = cr["Hujan Lebat"]
        acc_algo = cr["accuracy"] * 100
        interp_cm_teks = (
            f"Pada {algo_pilih} dengan skema {skema_pilih}, akurasi gabungan mencapai {fmt_id(acc_algo, 2, '%')}, "
            f"sedangkan kelas Hujan Lebat memperoleh recall {fmt_id(cr_lebat['recall'] * 100, 2, '%')} dan presisi "
            f"{fmt_id(cr_lebat['precision'] * 100, 2, '%')}."
        )
        render_interp(interp_cm_teks)

    with tab_cmp:
        by_skema_cr = cr_data.get("by_skema", {meta["skema_utama"]: cr_data})
        render_section_title(f"Perbandingan 4 Skema Penyeimbangan pada {algo_pilih} (Kelas Hujan Lebat)")
        df_cmp = _susun_df_cmp_skema(daftar_skema, by_skema_cr, algo_pilih)

        df_cmp_show = pd.DataFrame(
            {
                "Skema Penyeimbangan": df_cmp["Skema"],
                "Presisi Hujan Lebat (%)": df_cmp["Presisi Lebat"].map(lambda v: fmt_id(v, 2, "%")),
                "Recall Hujan Lebat (%)": df_cmp["Recall Lebat"].map(lambda v: fmt_id(v, 2, "%")),
                "F1 Hujan Lebat (%)": df_cmp["F1 Lebat"].map(lambda v: fmt_id(v, 2, "%")),
                "F1 Macro Keseluruhan (%)": df_cmp["F1 Macro"].map(lambda v: fmt_id(v, 2, "%")),
                "Akurasi Keseluruhan (%)": df_cmp["Akurasi"].map(lambda v: fmt_id(v, 2, "%")),
            }
        )
        st.dataframe(df_cmp_show, width="stretch", hide_index=True)

        with st.container(border=True):
            fig_cmp = go.Figure()
            for kol, warna in [
                ("Presisi Lebat", WARNA_UTAMA),
                ("Recall Lebat", WARNA_AKSEN),
                ("F1 Lebat", WARNA_BIRU),
            ]:
                fig_cmp.add_trace(
                    go.Bar(
                        name=kol,
                        x=df_cmp["Skema"],
                        y=df_cmp[kol],
                        text=[fmt_id(v, 2, "%") for v in df_cmp[kol]],
                        textposition="outside",
                        textfont=dict(size=13.5, color=WARNA_GELAP),
                        marker_color=warna,
                        hovertemplate=f"<b>%{{x}}</b><br>{kol}: %{{text}}<extra></extra>",
                    )
                )
            fig_cmp.update_layout(
                barmode="group",
                yaxis_title="Skor (%)",
                xaxis_title="Skema Penyeimbangan",
                yaxis_range=[0, max(df_cmp[["Presisi Lebat", "Recall Lebat", "F1 Lebat"]].max()) * 1.24],
            )
            apply_plotly_theme(fig_cmp, height=410, margin_b=82)
            st.plotly_chart(fig_cmp, width="stretch")

            best_f1_row = df_cmp.sort_values("F1 Lebat", ascending=False).iloc[0]
            interp_cmp_teks = (
                f"Untuk {algo_pilih}, perbandingan 4 skema menunjukkan F1 kelas Hujan Lebat tertinggi muncul pada skema "
                f"{best_f1_row['Skema']} ({fmt_id(best_f1_row['F1 Lebat'], 2, '%')}), dengan trade-off langsung antara "
                f"recall dan presisi saat resampling diterapkan."
            )
            render_interp(interp_cmp_teks)

    pdf_bytes_cm = buat_pdf_confusion_matrix_cached(
        skema_pilih,
        algo_pilih,
        ket_dinamis,
        interp_cm_teks,
        interp_cmp_teks,
    )
    slug_algo = pdf_export.slug_bersih(algo_pilih)
    slug_skema = pdf_export.slug_bersih(skema_pilih)
    dl_slot_cm.download_button(
        label="Unduh PDF",
        data=pdf_bytes_cm,
        file_name=f"confusion-matrix_{slug_algo}_{slug_skema}.pdf",
        mime="application/pdf",
        icon=":material/download:",
        key="btn_pdf_cm",
    )


# =====================================================================
# 7. EFEKTIVITAS PENYEIMBANGAN
# =====================================================================
elif slug_aktif == "penyeimbangan":
    render_page_header("Efektivitas Penyeimbangan & Uji Validasi", "4 Skema × 3 Algoritma")
    render_skema_banner(
        "Perbandingan 4 Skema Resampling",
        f"Tanpa penyeimbang, SMOTE saja, ADASYN saja, dan {meta['skema_utama']} (hanya pada data latih Stratified {fmt_int(meta['k_folds'])}-Fold CV).",
    )

    urutan_skema = meta["daftar_skema"]
    piv_f1 = df_skema.pivot(index="Algoritma", columns="Skema", values="F1 (macro)")[urutan_skema]
    z_f1 = piv_f1.to_numpy()
    text_f1 = [[fmt_id(v, 2, "%") for v in row] for row in z_f1]

    with st.container(border=True):
        render_section_title("Heatmap F1 Macro (%): Algoritma × Skema Penyeimbangan")
        fig_hm = buat_heatmap_kontras(
            z_mat=z_f1,
            x_labels=list(piv_f1.columns),
            y_labels=list(piv_f1.index),
            text_mat=text_f1,
            x_title="Skema Penyeimbangan",
            y_title="Algoritma",
            colorscale=[[0.0, "#EDF7F1"], [0.5, "#67B98B"], [1.0, WARNA_GELAP]],
            hover_tpl="Algoritma: %{y}<br>Skema: %{x}<br>F1 Macro: %{text}<extra></extra>",
            height=380,
            showscale=True,
            colorbar_title="F1 (%)",
            reverse_y=False,
        )
        st.plotly_chart(fig_hm, width="stretch")
        render_interp(
            f"Di seluruh empat skema termasuk {meta['skema_utama']}, Random Forest konsisten memperoleh F1 macro tertinggi "
            "dibanding Logistic Regression dan Gaussian Naive Bayes."
        )

    with st.container(border=True):
        render_section_title("Recall Hujan Lebat (%) per Skema Penyeimbangan")
        fig_rec = go.Figure()
        for algo in df_ringkasan["Algoritma"]:
            sub = df_skema[df_skema["Algoritma"] == algo].set_index("Skema").loc[urutan_skema].reset_index()
            fig_rec.add_trace(
                go.Bar(
                    name=algo,
                    x=sub["Skema"],
                    y=sub["Recall Hujan Lebat"],
                    text=[fmt_id(v, 2, "%") for v in sub["Recall Hujan Lebat"]],
                    textposition="outside",
                    textfont=dict(size=13.5, color=WARNA_GELAP),
                    marker_color=WARNA_ALGO[algo],
                    hovertemplate=f"<b>{algo}</b><br>%{{x}}<br>Recall Hujan Lebat: %{{text}}<extra></extra>",
                )
            )
        fig_rec.update_layout(
            barmode="group",
            yaxis_title="Recall Hujan Lebat (%)",
            xaxis_title="Skema Penyeimbangan",
            yaxis_range=[0, max(df_skema["Recall Hujan Lebat"]) * 1.2],
        )
        apply_plotly_theme(fig_rec, height=420, margin_b=82)
        st.plotly_chart(fig_rec, width="stretch")
        render_interp(
            f"Penerapan SMOTE saja, ADASYN saja, maupun {meta['skema_utama']} menaikkan recall Hujan Lebat dibanding "
            "Tanpa penyeimbang, namun peningkatan tinggi pada LR dan GNB diikuti rendahnya akurasi keseluruhan."
        )

    render_section_title(f"Uji Wilcoxon Random Forest: {meta['skema_utama']} vs Skema Lain")
    df_ws = pd.DataFrame(wilcoxon_data["rf_antar_skema"])
    df_ws_show = pd.DataFrame(
        {
            "Perbandingan": [f"{r['skema_utama']} vs {r['skema_pembanding']}" for _, r in df_ws.iterrows()],
            "F1 Utama (%)": [fmt_id(r["mean_utama_pct"], 2, "%") for _, r in df_ws.iterrows()],
            "F1 Pembanding (%)": [fmt_id(r["mean_pembanding_pct"], 2, "%") for _, r in df_ws.iterrows()],
            "Selisih (poin)": [fmt_id(r["selisih_poin"], 2, "", signed=True) for _, r in df_ws.iterrows()],
            "Nilai p": [fmt_id(r["p_value"], 4) for _, r in df_ws.iterrows()],
            "Signifikan (α = 0,05)": ["Ya" if r["signifikan"] else "Tidak" for _, r in df_ws.iterrows()],
        }
    )
    st.dataframe(df_ws_show, width="stretch", hide_index=True)

    c_sen, c_leak = st.columns([1.25, 0.85], gap="large")
    with c_sen:
        render_section_title(f"Sensitivitas Rasio SMOTE Tahap 1 ({meta['skema_utama']})")
        if df_sens.empty:
            st.info(
                "Tabel sensitivitas rasio SMOTE tidak tersedia karena `precompute.py` dijalankan dengan mode `--cepat`. "
                "Jalankan `python precompute.py` tanpa `--cepat` untuk menampilkan hasil rasio 0,25; 0,50; dan 0,75."
            )
        else:
            df_sens_show = pd.DataFrame(
                {
                    "Rasio SMOTE": [fmt_id(r["Rasio SMOTE"], 2) for _, r in df_sens.iterrows()],
                    "Algoritma": df_sens["Algoritma"],
                    "Accuracy (%)": [fmt_id(r["Accuracy"], 2, "%") for _, r in df_sens.iterrows()],
                    "F1 Macro (%)": [fmt_id(r["F1 (macro)"], 2, "%") for _, r in df_sens.iterrows()],
                    "Recall Lebat (%)": [fmt_id(r["Recall Hujan Lebat"], 2, "%") for _, r in df_sens.iterrows()],
                    "Presisi Lebat (%)": [fmt_id(r["Presisi_Hujan_Lebat_pct"], 2, "%") for _, r in df_sens.iterrows()],
                }
            )
            st.dataframe(df_sens_show, width="stretch", hide_index=True)

    with c_leak:
        render_section_title(f"Uji Kebocoran: Label Diacak ({meta['skema_utama']})")
        st.metric(
            "F1 Macro RF (Label Diacak)",
            fmt_id(uji_acak["f1_macro_rf_pct"], 2, "%"),
            delta=f"Asli: {fmt_id(rf_row['F1_macro_mean'], 2, '%')}",
            delta_color="off",
        )
        df_acak_tbl = pd.DataFrame(
            {
                "Algoritma": [d["algoritma"] for d in uji_acak["detail_algoritma"]],
                "Akurasi Acak (%)": [fmt_id(d["accuracy_mean_pct"], 2, "%") for d in uji_acak["detail_algoritma"]],
                "F1 Macro Acak (%)": [fmt_id(d["f1_macro_mean_pct"], 2, "%") for d in uji_acak["detail_algoritma"]],
            }
        )
        st.dataframe(df_acak_tbl, width="stretch", hide_index=True)
        render_interp(
            f"Saat label diacak pada skema {meta['skema_utama']}, F1 macro RF turun ke tingkat acak "
            f"({fmt_id(uji_acak['f1_macro_rf_pct'], 2, '%')}), membuktikan tidak ada kebocoran data."
        )


# =====================================================================
# 8. FEATURE IMPORTANCE
# =====================================================================
elif slug_aktif == "feature-importance":
    dl_slot_fi = render_page_header_dengan_pdf("Feature Importance Random Forest", meta["skema_utama"])
    render_skema_banner(
        meta["skema_utama"],
        f"Dihitung dari model Random Forest pada Stratified {fmt_int(meta['k_folds'])}-Fold CV (Permutation dievaluasi pada data uji tiap fold).",
    )

    df_mdi = df_imp.sort_values("MDI (Gini)", ascending=True)
    has_perm = not df_imp["Permutation (ΔF1 macro)"].isna().all()

    c_mdi, c_perm = st.columns(2, gap="large")
    with c_mdi:
        with st.container(border=True):
            render_section_title("Mean Decrease in Impurity (MDI / Gini)")
            max_mdi_x = float((df_mdi["MDI (Gini)"] + df_mdi["MDI std"]).max())
            fig_mdi = go.Figure(
                go.Bar(
                    x=df_mdi["MDI (Gini)"],
                    y=df_mdi["Fitur"],
                    orientation="h",
                    error_x=dict(type="data", array=df_mdi["MDI std"], visible=True, color=WARNA_GELAP),
                    marker_color=WARNA_UTAMA,
                    customdata=[fmt_id(v, 4) for v in df_mdi["MDI (Gini)"]],
                    hovertemplate="<b>%{y}</b><br>MDI: %{customdata}<extra></extra>",
                )
            )
            for _, row_i in df_mdi.iterrows():
                fig_mdi.add_annotation(
                    x=float(row_i["MDI (Gini)"] + row_i["MDI std"] + max_mdi_x * 0.03),
                    y=row_i["Fitur"],
                    text=fmt_id(row_i["MDI (Gini)"], 4),
                    showarrow=False,
                    xanchor="left",
                    font=dict(size=13.5, color=WARNA_GELAP, family="'Open Sans', sans-serif"),
                )
            fig_mdi.update_layout(
                xaxis_title="Skor MDI (± std)",
                yaxis_title="",
                xaxis_range=[0, max_mdi_x * 1.32],
            )
            apply_plotly_theme(fig_mdi, height=410, margin_b=54, legend_bottom=False)
            st.plotly_chart(fig_mdi, width="stretch")

    with c_perm:
        with st.container(border=True):
            render_section_title("Permutation Importance (ΔF1 Macro Data Uji)")
            if has_perm:
                df_perm = df_imp.sort_values("Permutation (ΔF1 macro)", ascending=True)
                max_perm_x = float((df_perm["Permutation (ΔF1 macro)"] + df_perm["Permutation std"]).max())
                fig_perm = go.Figure(
                    go.Bar(
                        x=df_perm["Permutation (ΔF1 macro)"],
                        y=df_perm["Fitur"],
                        orientation="h",
                        error_x=dict(type="data", array=df_perm["Permutation std"], visible=True, color=WARNA_GELAP),
                        marker_color=WARNA_BIRU,
                        customdata=[fmt_id(v, 4) for v in df_perm["Permutation (ΔF1 macro)"]],
                        hovertemplate="<b>%{y}</b><br>ΔF1 macro: %{customdata}<extra></extra>",
                    )
                )
                for _, row_i in df_perm.iterrows():
                    fig_perm.add_annotation(
                        x=float(row_i["Permutation (ΔF1 macro)"] + row_i["Permutation std"] + max_perm_x * 0.03),
                        y=row_i["Fitur"],
                        text=fmt_id(row_i["Permutation (ΔF1 macro)"], 4),
                        showarrow=False,
                        xanchor="left",
                        font=dict(size=13.5, color=WARNA_GELAP, family="'Open Sans', sans-serif"),
                    )
                fig_perm.update_layout(
                    xaxis_title="Penurunan F1 Macro (± std)",
                    yaxis_title="",
                    xaxis_range=[0, max_perm_x * 1.32],
                )
                apply_plotly_theme(fig_perm, height=410, margin_b=54, legend_bottom=False)
                st.plotly_chart(fig_perm, width="stretch")
            else:
                st.info(
                    "Permutation Importance belum dihitung karena `precompute.py` dijalankan dengan mode `--cepat`. "
                    "Jalankan `python precompute.py` tanpa `--cepat` untuk menampilkan grafik Permutation Importance."
                )

    render_section_title(f"Tabel Feature Importance ({meta['skema_utama']})")
    df_imp_show = pd.DataFrame(
        {
            "Fitur": df_imp["Fitur"],
            "Kode": df_imp["Fitur_Kode"],
            "MDI (Gini)": [fmt_mean_std(r["MDI (Gini)"], r["MDI std"], 4, "") for _, r in df_imp.iterrows()],
            "Permutation (ΔF1 macro)": [
                fmt_mean_std(r["Permutation (ΔF1 macro)"], r["Permutation std"], 4, "")
                if not np.isnan(r["Permutation (ΔF1 macro)"])
                else "—"
                for _, r in df_imp.iterrows()
            ],
        }
    )
    st.dataframe(df_imp_show, width="stretch", hide_index=True)

    top_mdi = df_imp.iloc[0]["Fitur"]
    if has_perm:
        top_perm = df_imp.sort_values("Permutation (ΔF1 macro)", ascending=False).iloc[0]["Fitur"]
        interp_fi_teks = (
            f"Pada Random Forest dengan skema {meta['skema_utama']}, fitur paling dominan menurut MDI adalah {top_mdi}, "
            f"sedangkan menurut Permutation Importance pada data uji adalah {top_perm}."
        )
    else:
        interp_fi_teks = (
            f"Berdasarkan MDI pada Random Forest skema {meta['skema_utama']}, fitur dengan kontribusi tertinggi adalah {top_mdi}."
        )
    render_interp(interp_fi_teks)

    pdf_bytes_fi = buat_pdf_feature_importance_cached(interp_fi_teks)
    slug_skema_fi = pdf_export.slug_bersih(meta["skema_utama"])
    dl_slot_fi.download_button(
        label="Unduh PDF",
        data=pdf_bytes_fi,
        file_name=f"feature-importance_random-forest_{slug_skema_fi}.pdf",
        mime="application/pdf",
        icon=":material/download:",
        key="btn_pdf_fi",
    )


# =====================================================================
# 9. ANALISIS TAMBAHAN
# =====================================================================
elif slug_aktif == "analisis-tambahan":
    dl_slot_analis = render_page_header_dengan_pdf("Analisis Tambahan: Ablasi & Evaluasi Per Bulan", meta["skema_utama"])
    render_skema_banner(
        meta["skema_utama"],
        f"Evaluasi lanjutan khusus Random Forest dengan pipeline {meta['skema_utama']} pada Stratified {fmt_int(meta['k_folds'])}-Fold CV.",
    )

    delta_acc = ablasi["Accuracy_mean"] - rf_row["Accuracy_mean"]
    delta_f1 = ablasi["F1_macro_mean"] - rf_row["F1_macro_mean"]
    delta_rec = ablasi["Recall_Lebat_mean"] - rf_row["Recall_Hujan_Lebat_mean"]

    a1, a2, a3, a4 = st.columns(4)
    a1.metric("Akurasi (6 Fitur)", fmt_id(rf_row["Accuracy_mean"], 2, "%"))
    a2.metric(
        "Akurasi Tanpa Koordinat",
        fmt_id(ablasi["Accuracy_mean"], 2, "%"),
        delta=f"{fmt_id(delta_acc, 2, ' poin', signed=True)}",
    )
    a3.metric(
        "F1 Macro Tanpa Koordinat",
        fmt_id(ablasi["F1_macro_mean"], 2, "%"),
        delta=f"{fmt_id(delta_f1, 2, ' poin', signed=True)}",
    )
    a4.metric(
        "Recall Lebat Tanpa Koordinat",
        fmt_id(ablasi["Recall_Lebat_mean"], 2, "%"),
        delta=f"{fmt_id(delta_rec, 2, ' poin', signed=True)}",
    )

    with st.container(border=True):
        render_section_title(f"1. Studi Ablasi Tanpa Koordinat XLONG & XLAT ({meta['skema_utama']})")
        df_abl_cmp = pd.DataFrame(
            {
                "Metrik": ["Accuracy", "F1 (macro)", "Recall Hujan Lebat"],
                "Dengan Koordinat (6 Fitur)": [
                    rf_row["Accuracy_mean"],
                    rf_row["F1_macro_mean"],
                    rf_row["Recall_Hujan_Lebat_mean"],
                ],
                "Tanpa Koordinat (4 Fitur)": [
                    ablasi["Accuracy_mean"],
                    ablasi["F1_macro_mean"],
                    ablasi["Recall_Lebat_mean"],
                ],
            }
        )
        fig_abl = go.Figure()
        fig_abl.add_trace(
            go.Bar(
                name="Dengan Koordinat (6 Fitur)",
                x=df_abl_cmp["Metrik"],
                y=df_abl_cmp["Dengan Koordinat (6 Fitur)"],
                text=[fmt_id(v, 2, "%") for v in df_abl_cmp["Dengan Koordinat (6 Fitur)"]],
                textposition="outside",
                textfont=dict(size=13.5, color=WARNA_GELAP),
                marker_color=WARNA_UTAMA,
            )
        )
        fig_abl.add_trace(
            go.Bar(
                name="Tanpa Koordinat (4 Fitur)",
                x=df_abl_cmp["Metrik"],
                y=df_abl_cmp["Tanpa Koordinat (4 Fitur)"],
                text=[fmt_id(v, 2, "%") for v in df_abl_cmp["Tanpa Koordinat (4 Fitur)"]],
                textposition="outside",
                textfont=dict(size=13.5, color=WARNA_GELAP),
                marker_color=WARNA_AKSEN,
            )
        )
        fig_abl.update_layout(
            barmode="group",
            yaxis_title="Skor (%)",
            xaxis_title="Metrik Evaluasi",
            yaxis_range=[0, max(df_abl_cmp["Dengan Koordinat (6 Fitur)"]) * 1.22],
        )
        apply_plotly_theme(fig_abl, height=390, margin_b=78)
        st.plotly_chart(fig_abl, width="stretch")
        interp_ablasi_teks = (
            f"Pada skema {meta['skema_utama']}, penghapusan fitur koordinat menurunkan akurasi Random Forest dari "
            f"{fmt_id(rf_row['Accuracy_mean'], 2, '%')} menjadi {fmt_id(ablasi['Accuracy_mean'], 2, '%')}, yang menunjukkan "
            "ketergantungan model pada pola spasial Jawa Tengah."
        )
        render_interp(interp_ablasi_teks)

    with st.container(border=True):
        render_section_title(f"2. Evaluasi Per Bulan — Random Forest Out-of-Fold ({meta['skema_utama']})")
        fig_bln = go.Figure()
        for kol, warna in [
            ("Akurasi (%)", WARNA_UTAMA),
            ("F1 macro (%)", WARNA_BIRU),
            ("Recall Lebat (%)", WARNA_AKSEN),
        ]:
            fig_bln.add_trace(
                go.Scatter(
                    x=df_bulan["Bulan"],
                    y=df_bulan[kol],
                    mode="lines+markers",
                    name=kol,
                    line=dict(color=warna, width=3),
                    marker=dict(size=9),
                    connectgaps=False,
                    hovertemplate=f"<b>%{{x}}</b><br>{kol}: %{{y:.2f}}%<extra></extra>",
                )
            )
        fig_bln.update_layout(
            xaxis_title="Bulan",
            yaxis_title="Skor (%)",
            yaxis_range=[0, 106],
        )
        apply_plotly_theme(fig_bln, height=410, margin_b=82)
        st.plotly_chart(fig_bln, width="stretch")

        df_bln_show = pd.DataFrame(
            {
                "Bulan": df_bulan["Bulan"],
                "Jumlah Baris": df_bulan["Baris"].map(fmt_int),
                "Kejadian Hujan Lebat": df_bulan["Kejadian Lebat"].map(fmt_int),
                "Akurasi (%)": df_bulan["Akurasi (%)"].map(lambda v: fmt_id(v, 2, "%")),
                "F1 Macro (%)": df_bulan["F1 macro (%)"].map(lambda v: fmt_id(v, 2, "%")),
                "Recall Hujan Lebat (%)": df_bulan["Recall Lebat (%)"].map(lambda v: fmt_id(v, 2, "%")),
            }
        )
        st.dataframe(df_bln_show, width="stretch", hide_index=True)

        bln_max_lebat = df_bulan.sort_values("Kejadian Lebat", ascending=False).iloc[0]
        interp_bulan_teks = (
            f"Dengan skema {meta['skema_utama']}, kinerja bulanan Random Forest bervariasi mengikuti musim; kejadian Hujan Lebat "
            f"terbanyak muncul pada {bln_max_lebat['Bulan']} ({fmt_int(bln_max_lebat['Kejadian Lebat'])} kejadian) dengan "
            f"recall {fmt_id(bln_max_lebat['Recall Lebat (%)'], 2, '%')}."
        )
        render_interp(interp_bulan_teks)

    pdf_bytes_analis = buat_pdf_analisis_tambahan_cached(interp_ablasi_teks, interp_bulan_teks)
    slug_skema_an = pdf_export.slug_bersih(meta["skema_utama"])
    dl_slot_analis.download_button(
        label="Unduh PDF",
        data=pdf_bytes_analis,
        file_name=f"analisis-tambahan_random-forest_{slug_skema_an}.pdf",
        mime="application/pdf",
        icon=":material/download:",
        key="btn_pdf_analisis",
    )


# =====================================================================
# 10. DEMO KLASIFIKASI
# =====================================================================
elif slug_aktif == "demo":
    render_page_header("Demo Klasifikasi", f"{meta['skema_utama']} (Seluruh Data)")
    st.markdown(
        '<div class="accent-box"><b>Catatan Akademik:</b> Demonstrasi klasifikasi kondisi curah hujan harian dari data '
        "luaran model (KAMAJAYA BRIN) menggunakan Random Forest hasil penelitian. Bukan peringatan dini cuaca resmi.</div>",
        unsafe_allow_html=True,
    )
    render_skema_banner(
        meta["skema_utama"],
        f"Model demo dilatih satu kali pada seluruh {fmt_int(meta['total_baris'])} data dengan pipeline {meta['skema_utama']} + Random Forest.",
    )

    pipe_demo, le_demo, f_stats = latih_model_demo(
        tuple(meta["fitur"]),
        float(meta["rasio_smote"]),
        int(meta["seed"]),
    )

    df_contoh = muat_dataset_bersih(tuple(meta["fitur"]))
    for col in meta["fitur"]:
        k = f"demo_{col}"
        if k not in st.session_state:
            st.session_state[k] = float(f_stats[col]["median"])

    render_section_title("Input Parameter Atmosfer & Lokasi Piksel")
    st.write("Isi nilai secara manual atau muat contoh baris nyata dari dataset:")
    bp1, bp2, bp3, bp4 = st.columns(4)
    if bp1.button("Muat Contoh: Cerah", width="stretch"):
        row_s = df_contoh[df_contoh["LABEL_CUACA"] == "Cerah"].sample(1, random_state=int(meta["seed"])).iloc[0]
        for col in meta["fitur"]:
            st.session_state[f"demo_{col}"] = float(row_s[col])
    if bp2.button("Muat Contoh: Hujan Ringan-Sedang", width="stretch"):
        row_s = df_contoh[df_contoh["LABEL_CUACA"] == "Hujan Ringan-Sedang"].sample(1, random_state=int(meta["seed"])).iloc[0]
        for col in meta["fitur"]:
            st.session_state[f"demo_{col}"] = float(row_s[col])
    if bp3.button("Muat Contoh: Hujan Lebat", width="stretch"):
        row_s = df_contoh[df_contoh["LABEL_CUACA"] == "Hujan Lebat"].sample(1, random_state=int(meta["seed"])).iloc[0]
        for col in meta["fitur"]:
            st.session_state[f"demo_{col}"] = float(row_s[col])
    if bp4.button("Reset ke Median Dataset", width="stretch"):
        for col in meta["fitur"]:
            st.session_state[f"demo_{col}"] = float(f_stats[col]["median"])

    c1, c2, c3 = st.columns(3)
    with c1:
        in_t2 = st.number_input(
            "Suhu Permukaan — T2 (°C)",
            min_value=float(np.floor(f_stats["T2_Celcius"]["min"] - 5)),
            max_value=float(np.ceil(f_stats["T2_Celcius"]["max"] + 5)),
            step=0.1,
            format="%.2f",
            key="demo_T2_Celcius",
        )
        in_rh2 = st.number_input(
            "Kelembapan Relatif — RH2 (%)",
            min_value=0.0,
            max_value=100.0,
            step=0.5,
            format="%.2f",
            key="demo_RH2",
        )
    with c2:
        in_u10 = st.number_input(
            "Angin Zonal — U10 (m/s)",
            min_value=float(np.floor(f_stats["U10"]["min"] - 5)),
            max_value=float(np.ceil(f_stats["U10"]["max"] + 5)),
            step=0.1,
            format="%.2f",
            key="demo_U10",
        )
        in_v10 = st.number_input(
            "Angin Meridional — V10 (m/s)",
            min_value=float(np.floor(f_stats["V10"]["min"] - 5)),
            max_value=float(np.ceil(f_stats["V10"]["max"] + 5)),
            step=0.1,
            format="%.2f",
            key="demo_V10",
        )
    with c3:
        in_xlong = st.number_input(
            "Bujur — XLONG (°BT)",
            min_value=float(round(f_stats["XLONG"]["min"] - 0.5, 2)),
            max_value=float(round(f_stats["XLONG"]["max"] + 0.5, 2)),
            step=0.05,
            format="%.4f",
            key="demo_XLONG",
        )
        in_xlat = st.number_input(
            "Lintang — XLAT (°LS)",
            min_value=float(round(f_stats["XLAT"]["min"] - 0.5, 2)),
            max_value=float(round(f_stats["XLAT"]["max"] + 0.5, 2)),
            step=0.05,
            format="%.4f",
            key="demo_XLAT",
        )

    klik_klasifikasikan = st.button("Klasifikasikan", type="primary", width="stretch", key="btn_klasifikasikan_cuaca")

    nilai_input_map = {
        "T2_Celcius": in_t2,
        "RH2": in_rh2,
        "V10": in_v10,
        "U10": in_u10,
        "XLONG": in_xlong,
        "XLAT": in_xlat,
    }
    if klik_klasifikasikan or "demo_hasil" not in st.session_state:
        x_input = np.array([[nilai_input_map[col] for col in meta["fitur"]]], dtype=float)
        peluang_baru = pipe_demo.predict_proba(x_input)[0]
        idx_baru = int(np.argmax(peluang_baru))
        kelas_baru = str(le_demo.inverse_transform([idx_baru])[0])
        st.session_state["demo_hasil"] = {
            "peluang": [float(v) for v in peluang_baru],
            "idx": idx_baru,
            "kelas": kelas_baru,
        }

    hasil_demo = st.session_state["demo_hasil"]
    peluang = np.array(hasil_demo["peluang"], dtype=float)
    idx_tertinggi = int(hasil_demo["idx"])
    kelas_hasil = str(hasil_demo["kelas"])

    with st.container(border=True):
        render_section_title("Kelas Hasil Klasifikasi & Peluang Keanggotaan Tiap Kelas")
        r1, r2 = st.columns([0.85, 1.35], gap="large")
        with r1:
            warna_badge = WARNA_KELAS[kelas_hasil]
            st.markdown(
                f"""
                <div style="background:{WARNA_LATAR}; border:2px solid {warna_badge}; border-radius:16px; padding:22px; text-align:center;">
                    <div style="font-size:14px; color:{WARNA_GELAP}; font-weight:700;">Kelas Hasil Klasifikasi</div>
                    <div style="font-size:28px; font-weight:800; color:{warna_badge}; margin:8px 0;">{kelas_hasil}</div>
                    <div style="font-size:15px; color:{WARNA_GELAP};">{DESKRIPSI_KELAS_BMKG[kelas_hasil]}</div>
                    <div style="font-size:15px; margin-top:12px;">Peluang tertinggi: <b>{fmt_id(peluang[idx_tertinggi] * 100, 2, '%')}</b></div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with r2:
            df_prob = pd.DataFrame(
                {
                    "Kelas": list(le_demo.classes_),
                    "Peluang Keanggotaan (%)": peluang * 100,
                }
            )
            df_prob["Urut"] = df_prob["Kelas"].map({k: i for i, k in enumerate(URUTAN_KELAS)})
            df_prob = df_prob.sort_values("Urut", ascending=False)
            fig_prob = go.Figure(
                go.Bar(
                    x=df_prob["Peluang Keanggotaan (%)"],
                    y=df_prob["Kelas"],
                    orientation="h",
                    marker_color=[WARNA_KELAS[k] for k in df_prob["Kelas"]],
                    text=[fmt_id(v, 2, "%") for v in df_prob["Peluang Keanggotaan (%)"]],
                    textposition="outside",
                    textfont=dict(size=14, color=WARNA_GELAP),
                    hovertemplate="<b>%{y}</b>: %{text}<extra></extra>",
                )
            )
            fig_prob.update_layout(
                xaxis_title="Peluang Keanggotaan (%)",
                yaxis_title="",
                xaxis_range=[0, 118],
            )
            apply_plotly_theme(fig_prob, height=270, margin_b=52, margin_t=14, legend_bottom=False)
            st.plotly_chart(fig_prob, width="stretch")


# =====================================================================
# 11. TENTANG (MENGALIR, RINGAN, TANPA KARTU KOTAK-KOTAK, TANPA EMOJI)
# =====================================================================
elif slug_aktif == "tentang":
    render_page_header("Tentang Penelitian", meta["skema_utama"])

    w_smote = next(w for w in wilcoxon_data["rf_antar_skema"] if w["skema_pembanding"] == "SMOTE saja")
    w_adasyn = next(w for w in wilcoxon_data["rf_antar_skema"] if w["skema_pembanding"] == "ADASYN saja")

    st.markdown(
        f"""
        <h2 class="tentang-section-head" style="margin-top:8px;">Sumber Data</h2>
        <p class="tentang-prose">
            Data penelitian bersumber dari luaran model cuaca numerik <b>KAMAJAYA BRIN</b> untuk wilayah daratan Jawa Tengah
            ({fmt_int(meta['jumlah_piksel'])} piksel, {fmt_int(meta['jumlah_hari'])} hari, total {fmt_int(meta['total_baris'])} baris bersih),
            yang dikategorikan menjadi tiga kelas curah hujan harian BMKG: <i>Cerah</i> (&lt; 5 mm), <i>Hujan Ringan-Sedang</i> (5–50 mm),
            dan <i>Hujan Lebat</i> (&gt; 50 mm). Seluruh eksperimen merujuk pada berkas dataset tabular, batas poligon Jawa Tengah, dan
            skrip rujukan penelitian tanpa modifikasi.
        </p>

        <h2 class="tentang-section-head">Ringkasan Metodologi</h2>
        <div class="timeline-grid">
            <div class="timeline-step">
                <div class="timeline-num">LANGKAH 01</div>
                <div class="timeline-dot"></div>
                <div class="timeline-title">Data KAMAJAYA</div>
                <p class="timeline-desc">{fmt_int(meta['jumlah_piksel'])} piksel Jawa Tengah selama {fmt_int(meta['jumlah_hari'])} hari ({fmt_int(meta['total_baris'])} baris, {fmt_int(len(meta['fitur']))} fitur input).</p>
            </div>
            <div class="timeline-step">
                <div class="timeline-num">LANGKAH 02</div>
                <div class="timeline-dot"></div>
                <div class="timeline-title">SMOTE lalu ADASYN</div>
                <p class="timeline-desc">Penyeimbangan bertahap (rasio tahap 1 = {fmt_id(meta['rasio_smote'], 1)}) hanya pada data latih tiap lipatan.</p>
            </div>
            <div class="timeline-step">
                <div class="timeline-num">LANGKAH 03</div>
                <div class="timeline-dot"></div>
                <div class="timeline-title">Tiga Algoritma</div>
                <p class="timeline-desc">Random Forest, Logistic Regression, dan Gaussian Naive Bayes dievaluasi dengan Stratified {fmt_int(meta['k_folds'])}-Fold.</p>
            </div>
            <div class="timeline-step">
                <div class="timeline-num">LANGKAH 04</div>
                <div class="timeline-dot"></div>
                <div class="timeline-title">Evaluasi &amp; Wilcoxon</div>
                <p class="timeline-desc">Pengukuran akurasi, F1 macro, recall Hujan Lebat, serta uji beda Wilcoxon antar-model dan skema.</p>
            </div>
        </div>


        <hr class="team-divider" />
        <h2 class="tentang-section-head" style="margin-top:0;">Peneliti &amp; Pembimbing</h2>
        <div class="team-grid">
            <div class="team-person">
                <div class="avatar-monogram">RA</div>
                <div>
                    <div class="team-name">Revalina Fidiya Anugrah</div>
                    <div class="team-role">Peneliti · NIM H1D023011</div>
                </div>
            </div>
            <div class="team-person">
                <div class="avatar-monogram">SR</div>
                <div>
                    <div class="team-name">Ir. Swahesti Puspita Rahayu, S.Kom., M.T.</div>
                    <div class="team-role">Dosen Pembimbing I</div>
                </div>
            </div>
            <div class="team-person">
                <div class="avatar-monogram">MS</div>
                <div>
                    <div class="team-name">Moeng Sakmar, S.Kom., M.Kom.</div>
                    <div class="team-role">Dosen Pembimbing II</div>
                </div>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
