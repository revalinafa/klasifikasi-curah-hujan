# -*- coding: utf-8 -*-
"""
pdf_export.py
Modul pembuat berkas PDF (ukuran A4, margin 2 cm) untuk 5 halaman analisis
pada website Streamlit Klasifikasi Curah Hujan Harian KAMAJAYA BRIN.

Menggunakan matplotlib (backend "Agg", dpi 200) dan reportlab (pure Python)
serta menanamkan font DejaVu Sans dari assets/fonts/ agar kompatibel penuh
dengan karakter Indonesia, simbol (±, →, °, Δ, α), dan dapat berjalan di
Streamlit Community Cloud tanpa dependensi browser/kaleido.
"""

from __future__ import annotations

import io
import re
from datetime import datetime
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Patch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.pdfmetrics import registerFontFamily
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    Image,
    KeepTogether,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

# =====================================================================
# KONFIGURASI FONT, WARNA, DAN KONSTANTA
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
FONTS_DIR = BASE_DIR / "assets" / "fonts"

FONT_REGULAR = "DejaVuSans"
FONT_BOLD = "DejaVuSans-Bold"
FONT_ITALIC = "DejaVuSans-Oblique"
FONT_BOLD_ITALIC = "DejaVuSans-BoldOblique"

WARNA_UTAMA_HEX = "#1F7A4A"
WARNA_GELAP_HEX = "#0B3B2E"
WARNA_MUDA_HEX = "#DFF3E6"
WARNA_LATAR_HEX = "#F4FAF6"
WARNA_AKSEN_HEX = "#E8A317"
WARNA_BIRU_HEX = "#1F6FA8"

URUTAN_KELAS = ["Cerah", "Hujan Ringan-Sedang", "Hujan Lebat"]
LABEL_PENDEK_KELAS = {
    "Cerah": "Cerah",
    "Hujan Ringan-Sedang": "Ringan-Sedang",
    "Hujan Lebat": "Lebat",
}
WARNA_KELAS = {
    "Cerah": WARNA_UTAMA_HEX,
    "Hujan Ringan-Sedang": WARNA_BIRU_HEX,
    "Hujan Lebat": WARNA_AKSEN_HEX,
}


def _daftarkan_font() -> None:
    """Mendaftarkan keluarga font DejaVu Sans agar ReportLab & Matplotlib mendukung Unicode penuh."""
    if FONT_REGULAR not in pdfmetrics.getRegisteredFontNames():
        pdfmetrics.registerFont(TTFont(FONT_REGULAR, str(FONTS_DIR / "DejaVuSans.ttf")))
        pdfmetrics.registerFont(TTFont(FONT_BOLD, str(FONTS_DIR / "DejaVuSans-Bold.ttf")))
        pdfmetrics.registerFont(TTFont(FONT_ITALIC, str(FONTS_DIR / "DejaVuSans-Oblique.ttf")))
        pdfmetrics.registerFont(TTFont(FONT_BOLD_ITALIC, str(FONTS_DIR / "DejaVuSans-BoldOblique.ttf")))
        registerFontFamily(
            FONT_REGULAR,
            normal=FONT_REGULAR,
            bold=FONT_BOLD,
            italic=FONT_ITALIC,
            boldItalic=FONT_BOLD_ITALIC,
        )
    plt.rcParams["font.family"] = "DejaVu Sans"
    plt.rcParams["axes.edgecolor"] = "#C5E2D0"
    plt.rcParams["axes.linewidth"] = 0.8


# =====================================================================
# FUNGSI PEMFORMATAN ANGKA & NAMA BERKAS
# =====================================================================
def fmt_id(val: float | int | None, decimals: int = 2, suffix: str = "", signed: bool = False) -> str:
    """Memformat angka gaya Indonesia (titik ribuan, koma desimal)."""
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
    """Memformat rata-rata ± simpangan baku dalam gaya Indonesia."""
    return f"{fmt_id(mean_val, decimals)} ± {fmt_id(std_val, decimals)}{suffix}"


def slug_bersih(teks: str) -> str:
    """Mengubah teks menjadi slug huruf kecil tanpa spasi untuk nama file PDF."""
    s = teks.lower().replace("->", " ").replace("_", "-")
    s = re.sub(r"[^a-z0-9\-]+", "-", s)
    return re.sub(r"-{2,}", "-", s).strip("-")


# =====================================================================
# CANVAS BERNOMOR HALAMAN + HEADER/FOOTER A4
# =====================================================================
class _NumberedCanvas(canvas.Canvas):
    """Canvas ReportLab dua-tahap untuk menampilkan 'Halaman X dari Y' di footer."""

    def __init__(self, *args, header_info: dict | None = None, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states = []
        self._header_info = header_info or {}

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        num_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_header_footer(num_pages)
            super().showPage()
        super().save()

    def _draw_header_footer(self, page_count: int) -> None:
        width, height = A4
        margin = 2 * cm
        usable_w = width - 2 * margin
        info = self._header_info

        self.saveState()

        # --- HEADER ---
        y_top = height - 1.35 * cm
        self.setFillColor(colors.HexColor("#3B6656"))
        judul_skripsi = info.get("judul_skripsi", "")
        max_judul_w = usable_w - 3.6 * cm
        hdr_font_size = 7.4
        if pdfmetrics.stringWidth(judul_skripsi, FONT_REGULAR, hdr_font_size) > max_judul_w:
            hdr_font_size = 6.5
        while len(judul_skripsi) > 10 and pdfmetrics.stringWidth(judul_skripsi, FONT_REGULAR, hdr_font_size) > max_judul_w:
            judul_skripsi = judul_skripsi[:-4].rstrip() + "..."
        self.setFont(FONT_REGULAR, hdr_font_size)
        self.drawString(margin, y_top, judul_skripsi)

        self.setFont(FONT_REGULAR, 8.0)
        self.drawRightString(width - margin, y_top, f"Diunduh: {info.get('tanggal_unduh', '')}")

        self.setFont(FONT_BOLD, 14)
        self.setFillColor(colors.HexColor(WARNA_GELAP_HEX))
        self.drawString(margin, y_top - 0.62 * cm, info.get("nama_halaman", ""))

        self.setStrokeColor(colors.HexColor("#BCE2CA"))
        self.setLineWidth(1.0)
        self.line(margin, y_top - 0.85 * cm, margin + usable_w, y_top - 0.85 * cm)

        # --- FOOTER ---
        y_foot = 1.35 * cm
        self.setStrokeColor(colors.HexColor("#D5E8DC"))
        self.setLineWidth(0.75)
        self.line(margin, y_foot + 0.35 * cm, margin + usable_w, y_foot + 0.35 * cm)

        self.setFont(FONT_REGULAR, 8.2)
        self.setFillColor(colors.HexColor("#3B6656"))
        self.drawString(margin, y_foot, "Revalina Fidiya Anugrah (H1D023011) - Informatika Unsoed")

        self.setFont(FONT_BOLD, 8.2)
        self.setFillColor(colors.HexColor(WARNA_GELAP_HEX))
        self.drawRightString(width - margin, y_foot, f"Halaman {self._pageNumber} dari {page_count}")

        self.restoreState()


def _buat_styles() -> dict[str, ParagraphStyle]:
    """Menyiapkan style paragraf konsisten dengan font DejaVu Sans."""
    base = getSampleStyleSheet()
    return {
        "h2": ParagraphStyle(
            "PdfH2",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=11.5,
            leading=15,
            textColor=colors.HexColor(WARNA_GELAP_HEX),
            spaceBefore=8,
            spaceAfter=5,
        ),
        "body": ParagraphStyle(
            "PdfBody",
            parent=base["Normal"],
            fontName=FONT_REGULAR,
            fontSize=9.3,
            leading=13.5,
            textColor=colors.HexColor(WARNA_GELAP_HEX),
            spaceAfter=6,
        ),
        "interp": ParagraphStyle(
            "PdfInterp",
            parent=base["Normal"],
            fontName=FONT_REGULAR,
            fontSize=9.0,
            leading=13.2,
            textColor=colors.HexColor(WARNA_GELAP_HEX),
        ),
        "tbl_hdr": ParagraphStyle(
            "PdfTblHdr",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=8.4,
            leading=11,
            textColor=colors.white,
            alignment=TA_LEFT,
        ),
        "tbl_hdr_r": ParagraphStyle(
            "PdfTblHdrR",
            parent=base["Normal"],
            fontName=FONT_BOLD,
            fontSize=8.4,
            leading=11,
            textColor=colors.white,
            alignment=TA_RIGHT,
        ),
        "tbl_cell": ParagraphStyle(
            "PdfTblCell",
            parent=base["Normal"],
            fontName=FONT_REGULAR,
            fontSize=8.3,
            leading=11,
            textColor=colors.HexColor(WARNA_GELAP_HEX),
            alignment=TA_LEFT,
        ),
        "tbl_cell_r": ParagraphStyle(
            "PdfTblCellR",
            parent=base["Normal"],
            fontName=FONT_REGULAR,
            fontSize=8.3,
            leading=11,
            textColor=colors.HexColor(WARNA_GELAP_HEX),
            alignment=TA_RIGHT,
        ),
    }


def _buat_doc(buf: io.BytesIO, meta: dict, nama_halaman: str) -> tuple[SimpleDocTemplate, dict]:
    """Menginisialisasi SimpleDocTemplate A4 dengan margin 2 cm."""
    _daftarkan_font()
    header_info = {
        "judul_skripsi": meta["judul"],
        "nama_halaman": nama_halaman,
        "tanggal_unduh": datetime.now().strftime("%d-%m-%Y"),
    }
    doc = SimpleDocTemplate(
        buf,
        pagesize=A4,
        leftMargin=2 * cm,
        rightMargin=2 * cm,
        topMargin=2.65 * cm,
        bottomMargin=2.15 * cm,
        title=f"{nama_halaman} — KAMAJAYA BRIN",
        author="Revalina Fidiya Anugrah (H1D023011)",
    )
    return doc, header_info


def _render_pdf(buf: io.BytesIO, doc: SimpleDocTemplate, story: list, header_info: dict) -> bytes:
    """Membangun PDF menggunakan _NumberedCanvas dan mengembalikan bytes."""
    doc.build(
        story,
        canvasmaker=lambda *args, **kwargs: _NumberedCanvas(*args, header_info=header_info, **kwargs),
    )
    return buf.getvalue()


def _blok_keterangan(styles: dict, baris_ket: list[str]) -> Table:
    """Membuat kotak keterangan skema/evaluasi dengan aksen garis kiri hijau."""
    isi = "<br/>".join(baris_ket)
    tbl = Table([[Paragraph(isi, styles["interp"])]], colWidths=[17 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(WARNA_LATAR_HEX)),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor(WARNA_UTAMA_HEX)),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def _blok_interpretasi(styles: dict, teks: str) -> Table:
    """Membuat kotak kalimat interpretasi konsisten dengan tampilan website."""
    tbl = Table([[Paragraph(f"<b>Interpretasi:</b> {teks}", styles["interp"])]], colWidths=[17 * cm])
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), colors.HexColor(WARNA_LATAR_HEX)),
                ("LINEBEFORE", (0, 0), (0, -1), 3.0, colors.HexColor(WARNA_UTAMA_HEX)),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    return tbl


def _tabel_standar(
    headers: list[str],
    rows: list[list[str]],
    col_widths: list[float],
    styles: dict,
    right_align_cols: set[int] | None = None,
) -> Table:
    """Membuat tabel ReportLab bergaya hijau yang otomatis pecah halaman dengan header berulang."""
    right_align_cols = right_align_cols or set()
    data = [
        [
            Paragraph(h, styles["tbl_hdr_r"] if i in right_align_cols else styles["tbl_hdr"])
            for i, h in enumerate(headers)
        ]
    ]
    for r in rows:
        data.append(
            [
                Paragraph(str(val), styles["tbl_cell_r"] if i in right_align_cols else styles["tbl_cell"])
                for i, val in enumerate(r)
            ]
        )
    tbl = Table(data, colWidths=col_widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(WARNA_GELAP_HEX)),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor(WARNA_LATAR_HEX)]),
                ("GRID", (0, 0), (-1, -1), 0.45, colors.HexColor("#D5E8DC")),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return tbl


def _fig_to_image(fig: plt.Figure, width_cm: float = 17.0) -> Image:
    """Merender matplotlib Figure (dpi 200) ke ReportLab Image proporsional."""
    img_buf = io.BytesIO()
    fig.savefig(img_buf, format="png", dpi=200, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    img_buf.seek(0)
    img_arr = matplotlib.image.imread(img_buf, format="png")
    h_px, w_px = img_arr.shape[:2]
    img_buf.seek(0)
    w_pt = width_cm * cm
    h_pt = w_pt * (h_px / w_px)
    return Image(img_buf, width=w_pt, height=h_pt)


def _gambar_batas_jateng(ax: plt.Axes, geojson_data: dict | None) -> None:
    """Menggambar garis batas poligon Jawa Tengah dari GeoJSON pada sumbu matplotlib."""
    if not geojson_data:
        return
    coords_multi = geojson_data.get("geometry", {}).get("coordinates", [])
    for poly in coords_multi:
        for ring in poly:
            lons = [pt[0] for pt in ring]
            lats = [pt[1] for pt in ring]
            ax.plot(lons, lats, color=WARNA_GELAP_HEX, linewidth=0.9, alpha=0.55, zorder=1)


def _format_ket_skema(nama_skema: str) -> str:
    """Mengembalikan teks deskripsi skema penyeimbangan untuk PDF."""
    if nama_skema == "Tanpa penyeimbang":
        return "Tanpa penyeimbang (data latih apa adanya)"
    return f"{nama_skema}, hanya pada data latih tiap fold (data uji tetap asli)"


# =====================================================================
# 1. PDF HALAMAN PETA HARIAN
# =====================================================================
def bangun_pdf_peta_harian(
    meta: dict,
    df_oof: pd.DataFrame,
    tgl_pilih: str,
    geojson_data: dict | None,
    interpretasi_teks: str,
) -> bytes:
    """Membangun PDF halaman Peta Harian mengikuti tanggal terpilih."""
    _daftarkan_font()
    styles = _buat_styles()
    buf = io.BytesIO()
    doc, header_info = _buat_doc(buf, meta, "Peta Harian: Aktual vs Hasil Klasifikasi")

    sub = df_oof[df_oof["XTIME"].dt.strftime("%Y-%m-%d") == tgl_pilih].copy()
    jml_total = int(len(sub))
    jml_benar = int((sub["AKTUAL"] == sub["KLASIFIKASI_RF"]).sum())
    akr_harian = float((jml_benar / jml_total * 100) if jml_total else 0.0)

    # Gambar dua peta berdampingan dengan matplotlib
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 4.3), sharex=True, sharey=True)
    for ax, col_val, judul_sub in [
        (axes[0], "AKTUAL", f"Kelas Aktual — {tgl_pilih}"),
        (axes[1], "KLASIFIKASI_RF", f"Hasil Klasifikasi RF (OOF) — {tgl_pilih}"),
    ]:
        _gambar_batas_jateng(ax, geojson_data)
        for kls in URUTAN_KELAS:
            pts = sub[sub[col_val] == kls]
            if not pts.empty:
                ax.scatter(
                    pts["XLONG"],
                    pts["XLAT"],
                    c=WARNA_KELAS[kls],
                    s=38,
                    alpha=0.92,
                    edgecolors="white",
                    linewidths=0.4,
                    label=kls,
                    zorder=3,
                )
        ax.set_title(judul_sub, fontsize=10.5, fontweight="bold", color=WARNA_GELAP_HEX, pad=8)
        ax.set_xlabel("Bujur (°BT)", fontsize=9, color=WARNA_GELAP_HEX)
        ax.grid(True, linestyle="--", linewidth=0.45, alpha=0.5, color="#CFE8D8")
        ax.tick_params(labelsize=8.5, colors=WARNA_GELAP_HEX)
        ax.set_aspect("equal", adjustable="box")
    axes[0].set_ylabel("Lintang (°LS)", fontsize=9, color=WARNA_GELAP_HEX)

    handles = [Patch(facecolor=WARNA_KELAS[k], label=k) for k in URUTAN_KELAS]
    fig.legend(
        handles=handles,
        loc="lower center",
        ncol=3,
        frameon=False,
        fontsize=9,
        bbox_to_anchor=(0.5, -0.02),
    )
    fig.tight_layout(rect=[0, 0.06, 1, 1])

    # Ringkasan jumlah piksel per kelas (urutan ordinal)
    rows_kelas = []
    for kls in URUTAN_KELAS:
        n_akt = int((sub["AKTUAL"] == kls).sum())
        n_klf = int((sub["KLASIFIKASI_RF"] == kls).sum())
        rows_kelas.append([kls, fmt_int(n_akt), fmt_int(n_klf), fmt_id(n_klf - n_akt, 0, " piksel", signed=True)])

    story = [
        _blok_keterangan(
            styles,
            [
                f"<b>Skema Penyeimbangan:</b> {_format_ket_skema(meta['skema_utama'])}",
                f"<b>Algoritma:</b> Random Forest (klasifikasi out-of-fold) | <b>Evaluasi:</b> Stratified {fmt_int(meta['k_folds'])}-Fold CV",
                f"<b>Tanggal Pengamatan:</b> {tgl_pilih} | <b>Klasifikasi Benar:</b> {fmt_int(jml_benar)} dari {fmt_int(jml_total)} piksel ({fmt_id(akr_harian, 2, '%')})",
            ],
        ),
        Spacer(1, 0.35 * cm),
        Paragraph(f"Peta Sebaran Spasial Piksel ({tgl_pilih})", styles["h2"]),
        _fig_to_image(fig, width_cm=17.0),
        Spacer(1, 0.3 * cm),
        Paragraph("Ringkasan Jumlah Piksel per Kelas", styles["h2"]),
        _tabel_standar(
            ["Kelas Curah Hujan", "Piksel Aktual", "Piksel Klasifikasi RF", "Selisih"],
            rows_kelas,
            [6.2 * cm, 3.6 * cm, 4.0 * cm, 3.2 * cm],
            styles,
            right_align_cols={1, 2, 3},
        ),
        Spacer(1, 0.3 * cm),
        _blok_interpretasi(styles, interpretasi_teks),
    ]
    return _render_pdf(buf, doc, story, header_info)


# =====================================================================
# 2. PDF HALAMAN DATA & DISTRIBUSI KELAS
# =====================================================================
def bangun_pdf_data_distribusi(
    meta: dict,
    df_dist: pd.DataFrame,
    df_contoh_10: pd.DataFrame,
    df_px: pd.DataFrame,
    geojson_data: dict | None,
    interpretasi_dist: str,
    interpretasi_peta: str,
) -> bytes:
    """Membangun PDF halaman Data & Distribusi Kelas."""
    _daftarkan_font()
    styles = _buat_styles()
    buf = io.BytesIO()
    doc, header_info = _buat_doc(buf, meta, "Data & Distribusi Kelas")

    # 1. Bar chart distribusi 3 kelas (urutan ordinal)
    fig_bar, ax_b = plt.subplots(figsize=(7.6, 3.3))
    x_pos = np.arange(len(df_dist))
    bars = ax_b.bar(
        x_pos,
        df_dist["persentase"],
        color=[WARNA_KELAS[k] for k in df_dist["kelas"]],
        width=0.52,
        zorder=3,
    )
    ax_b.axhline(
        meta["baseline_akurasi_pct"],
        color=WARNA_GELAP_HEX,
        linestyle="--",
        linewidth=1.1,
        zorder=4,
        label=f"Baseline Mayoritas: {fmt_id(meta['baseline_akurasi_pct'], 2, '%')}",
    )
    for bar, (_, row) in zip(bars, df_dist.iterrows()):
        h = bar.get_height()
        ax_b.text(
            bar.get_x() + bar.get_width() / 2,
            h + 1.8,
            f"{fmt_int(row['jumlah'])} ({fmt_id(row['persentase'], 2, '%')})",
            ha="center",
            va="bottom",
            fontsize=8.8,
            fontweight="bold",
            color=WARNA_GELAP_HEX,
        )
    ax_b.set_xticks(x_pos)
    ax_b.set_xticklabels(df_dist["kelas"], fontsize=9.2, color=WARNA_GELAP_HEX)
    ax_b.set_ylabel("Persentase Data (%)", fontsize=9.2, color=WARNA_GELAP_HEX)
    ax_b.set_ylim(0, max(df_dist["persentase"]) * 1.24)
    ax_b.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.55, zorder=0)
    ax_b.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D5E8DC", fontsize=8.5)
    fig_bar.tight_layout()

    # 2. Peta sebaran 86 piksel
    fig_map, ax_m = plt.subplots(figsize=(7.6, 3.6))
    _gambar_batas_jateng(ax_m, geojson_data)
    for kls in URUTAN_KELAS:
        pts = df_px[df_px["Dominan"] == kls]
        if not pts.empty:
            ax_m.scatter(
                pts["XLONG"],
                pts["XLAT"],
                c=WARNA_KELAS[kls],
                s=44,
                alpha=0.92,
                edgecolors="white",
                linewidths=0.45,
                label=kls,
                zorder=3,
            )
    ax_m.set_xlabel("Bujur (°BT)", fontsize=9, color=WARNA_GELAP_HEX)
    ax_m.set_ylabel("Lintang (°LS)", fontsize=9, color=WARNA_GELAP_HEX)
    ax_m.grid(True, linestyle="--", linewidth=0.45, alpha=0.5, color="#CFE8D8")
    ax_m.tick_params(labelsize=8.5, colors=WARNA_GELAP_HEX)
    ax_m.set_aspect("equal", adjustable="box")
    ax_m.legend(
        handles=[Patch(facecolor=WARNA_KELAS[k], label=k) for k in URUTAN_KELAS],
        loc="upper center",
        bbox_to_anchor=(0.5, -0.15),
        ncol=3,
        frameon=False,
        fontsize=8.8,
    )
    fig_map.tight_layout()

    # Tabel distribusi kelas
    rows_dist = [
        [r["kelas"], fmt_int(r["jumlah"]), fmt_id(r["persentase"], 2, "%")]
        for _, r in df_dist.iterrows()
    ]
    rows_dist.append(["Total Data Valid", fmt_int(meta["total_baris"]), fmt_id(100.0, 2, "%")])

    # Tabel 10 baris contoh data
    kol_contoh = ["XTIME", "T2_Celcius", "RH2", "V10", "U10", "XLONG", "XLAT", "LABEL_CUACA"]
    rows_contoh = []
    for _, r in df_contoh_10.head(10).iterrows():
        tgl_str = r["XTIME"].strftime("%Y-%m-%d") if hasattr(r["XTIME"], "strftime") else str(r["XTIME"])[:10]
        rows_contoh.append(
            [
                tgl_str,
                fmt_id(r["T2_Celcius"], 2),
                fmt_id(r["RH2"], 2),
                fmt_id(r["V10"], 2),
                fmt_id(r["U10"], 2),
                fmt_id(r["XLONG"], 3),
                fmt_id(r["XLAT"], 3),
                str(r["LABEL_CUACA"]),
            ]
        )

    story = [
        _blok_keterangan(
            styles,
            [
                f"<b>Cakupan Dataset:</b> {fmt_int(meta['total_baris'])} baris valid (dari {fmt_int(meta['total_baris_mentah'])} baris awal) · {fmt_int(meta['jumlah_piksel'])} piksel × {fmt_int(meta['jumlah_hari'])} hari ({meta['tanggal_mulai']} s.d. {meta['tanggal_akhir']})",
                f"<b>Skema Penyeimbangan Utama:</b> {_format_ket_skema(meta['skema_utama'])} | <b>Evaluasi:</b> Stratified {fmt_int(meta['k_folds'])}-Fold CV",
                f"<b>Baseline Kelas Mayoritas ({meta['baseline_kelas']}):</b> {fmt_id(meta['baseline_akurasi_pct'], 2, '%')}",
            ],
        ),
        Spacer(1, 0.3 * cm),
        Paragraph("Distribusi Tiga Kelas Curah Hujan Harian BMKG", styles["h2"]),
        _fig_to_image(fig_bar, width_cm=16.5),
        Spacer(1, 0.2 * cm),
        _tabel_standar(
            ["Kelas Curah Hujan", "Jumlah Baris", "Proporsi (%)"],
            rows_dist,
            [8.0 * cm, 4.5 * cm, 4.5 * cm],
            styles,
            right_align_cols={1, 2},
        ),
        Spacer(1, 0.2 * cm),
        _blok_interpretasi(styles, interpretasi_dist),
        Spacer(1, 0.35 * cm),
        KeepTogether(
            [
                Paragraph(f"Peta Sebaran {fmt_int(meta['jumlah_piksel'])} Piksel Daratan Jawa Tengah", styles["h2"]),
                _fig_to_image(fig_map, width_cm=16.5),
                Spacer(1, 0.2 * cm),
                _blok_interpretasi(styles, interpretasi_peta),
            ]
        ),
        Spacer(1, 0.35 * cm),
        KeepTogether(
            [
                Paragraph("Contoh Data Input & Label (10 Baris Pertama)", styles["h2"]),
                _tabel_standar(
                    ["Tanggal", "T2 (°C)", "RH2 (%)", "V10", "U10", "XLONG", "XLAT", "Label Cuaca"],
                    rows_contoh,
                    [2.35 * cm, 1.65 * cm, 1.75 * cm, 1.55 * cm, 1.55 * cm, 1.95 * cm, 1.95 * cm, 4.25 * cm],
                    styles,
                    right_align_cols={1, 2, 3, 4, 5, 6},
                ),
            ]
        ),
    ]
    return _render_pdf(buf, doc, story, header_info)


# =====================================================================
# 3. PDF HALAMAN CONFUSION MATRIX & LAPORAN KLASIFIKASI
# =====================================================================
def bangun_pdf_confusion_matrix(
    meta: dict,
    skema_pilih: str,
    algo_pilih: str,
    mat_ord: np.ndarray,
    cr_dict: dict,
    df_cmp_4skema: pd.DataFrame,
    ket_dinamis: str,
    interpretasi_cm: str,
    interpretasi_cmp: str,
) -> bytes:
    """Membangun PDF halaman Confusion Matrix & Laporan Klasifikasi mengikuti pilihan skema & algoritma."""
    _daftarkan_font()
    styles = _buat_styles()
    buf = io.BytesIO()
    doc, header_info = _buat_doc(buf, meta, "Confusion Matrix & Laporan Klasifikasi")

    label_pendek = [LABEL_PENDEK_KELAS[k] for k in URUTAN_KELAS]
    cmap_hijau = matplotlib.colors.LinearSegmentedColormap.from_list(
        "kamajaya_green", ["#EFF8F2", "#67B98B", WARNA_GELAP_HEX]
    )

    fig_cm, ax = plt.subplots(figsize=(6.4, 4.2))
    im = ax.imshow(mat_ord, cmap=cmap_hijau, aspect="auto")
    cbar = fig_cm.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.ax.tick_params(labelsize=8.5, colors=WARNA_GELAP_HEX)
    cbar.set_label("Jumlah", fontsize=9, color=WARNA_GELAP_HEX)

    z_min, z_max = float(mat_ord.min()), float(mat_ord.max())
    span = z_max - z_min if z_max > z_min else 1.0
    for r in range(mat_ord.shape[0]):
        for c in range(mat_ord.shape[1]):
            val = int(mat_ord[r, c])
            norm = (val - z_min) / span
            txt_col = "#FFFFFF" if norm >= 0.48 else WARNA_GELAP_HEX
            ax.text(c, r, fmt_int(val), ha="center", va="center", fontsize=11, fontweight="bold", color=txt_col)

    ax.set_xticks(range(len(label_pendek)))
    ax.set_xticklabels(label_pendek, fontsize=9.5, color=WARNA_GELAP_HEX)
    ax.set_yticks(range(len(label_pendek)))
    ax.set_yticklabels(label_pendek, fontsize=9.5, color=WARNA_GELAP_HEX)
    ax.set_xlabel("Kelas Hasil Klasifikasi", fontsize=9.8, fontweight="bold", color=WARNA_GELAP_HEX, labelpad=8)
    ax.set_ylabel("Kelas Aktual", fontsize=9.8, fontweight="bold", color=WARNA_GELAP_HEX, labelpad=8)
    ax.set_title(f"{algo_pilih} — Skema: {skema_pilih}", fontsize=10.5, fontweight="bold", color=WARNA_GELAP_HEX, pad=10)
    fig_cm.tight_layout()

    # Tabel Classification Report (urutan ordinal)
    rows_cr = []
    for kls in URUTAN_KELAS:
        item = cr_dict[kls]
        rows_cr.append(
            [
                kls,
                fmt_id(item["precision"] * 100, 2, "%"),
                fmt_id(item["recall"] * 100, 2, "%"),
                fmt_id(item["f1-score"] * 100, 2, "%"),
                fmt_int(item["support"]),
            ]
        )
    for ringkas_key, label_tampil in [("macro avg", "Rata-rata Macro"), ("weighted avg", "Rata-rata Weighted")]:
        item = cr_dict[ringkas_key]
        rows_cr.append(
            [
                label_tampil,
                fmt_id(item["precision"] * 100, 2, "%"),
                fmt_id(item["recall"] * 100, 2, "%"),
                fmt_id(item["f1-score"] * 100, 2, "%"),
                fmt_int(item["support"]),
            ]
        )

    # Tabel Perbandingan 4 Skema untuk kelas Hujan Lebat
    rows_cmp = [
        [
            str(r["Skema"]),
            fmt_id(r["Presisi Lebat"], 2, "%"),
            fmt_id(r["Recall Lebat"], 2, "%"),
            fmt_id(r["F1 Lebat"], 2, "%"),
            fmt_id(r["F1 Macro"], 2, "%"),
            fmt_id(r["Akurasi"], 2, "%"),
        ]
        for _, r in df_cmp_4skema.iterrows()
    ]

    story = [
        _blok_keterangan(
            styles,
            [
                f"<b>Algoritma Terpilih:</b> {algo_pilih}",
                f"<b>Skema Penyeimbangan:</b> {_format_ket_skema(skema_pilih)}",
                f"<b>Keterangan Evaluasi:</b> {ket_dinamis}",
            ],
        ),
        Spacer(1, 0.3 * cm),
        Paragraph(f"Confusion Matrix — {algo_pilih} ({skema_pilih})", styles["h2"]),
        _fig_to_image(fig_cm, width_cm=14.2),
        Spacer(1, 0.25 * cm),
        Paragraph(f"Detail Laporan Klasifikasi — {algo_pilih} | {skema_pilih}", styles["h2"]),
        _tabel_standar(
            ["Kelas / Ringkasan", "Presisi (%)", "Recall (%)", "F1-Score (%)", "Support"],
            rows_cr,
            [5.8 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm, 2.8 * cm],
            styles,
            right_align_cols={1, 2, 3, 4},
        ),
        Spacer(1, 0.2 * cm),
        _blok_interpretasi(styles, interpretasi_cm),
        Spacer(1, 0.35 * cm),
        KeepTogether(
            [
                Paragraph(f"Perbandingan 4 Skema pada {algo_pilih} (Kelas Hujan Lebat)", styles["h2"]),
                _tabel_standar(
                    ["Skema", "Presisi Lebat", "Recall Lebat", "F1 Lebat", "F1 Macro", "Akurasi"],
                    rows_cmp,
                    [4.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm, 2.5 * cm],
                    styles,
                    right_align_cols={1, 2, 3, 4, 5},
                ),
                Spacer(1, 0.2 * cm),
                _blok_interpretasi(styles, interpretasi_cmp),
            ]
        ),
    ]
    return _render_pdf(buf, doc, story, header_info)


# =====================================================================
# 4. PDF HALAMAN FEATURE IMPORTANCE
# =====================================================================
def bangun_pdf_feature_importance(
    meta: dict,
    df_imp: pd.DataFrame,
    interpretasi_teks: str,
) -> bytes:
    """Membangun PDF halaman Feature Importance Random Forest."""
    _daftarkan_font()
    styles = _buat_styles()
    buf = io.BytesIO()
    doc, header_info = _buat_doc(buf, meta, "Feature Importance Random Forest")

    df_mdi = df_imp.sort_values("MDI (Gini)", ascending=True)
    has_perm = not df_imp["Permutation (ΔF1 macro)"].isna().all()

    if has_perm:
        fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.1))
        panels = [
            (axes[0], df_mdi, "MDI (Gini)", "MDI std", "Mean Decrease in Impurity (MDI / Gini)", "Skor MDI (± std)", WARNA_UTAMA_HEX),
            (axes[1], df_imp.sort_values("Permutation (ΔF1 macro)", ascending=True), "Permutation (ΔF1 macro)", "Permutation std", "Permutation Importance (ΔF1 Macro)", "Penurunan F1 Macro (± std)", WARNA_BIRU_HEX),
        ]
    else:
        fig, ax0 = plt.subplots(1, 1, figsize=(7.2, 4.0))
        panels = [
            (ax0, df_mdi, "MDI (Gini)", "MDI std", "Mean Decrease in Impurity (MDI / Gini)", "Skor MDI (± std)", WARNA_UTAMA_HEX),
        ]

    for ax, df_sub, col_val, col_std, judul_sub, xlabel, warna in panels:
        y_pos = np.arange(len(df_sub))
        vals = df_sub[col_val].to_numpy()
        stds = df_sub[col_std].to_numpy()
        max_x = float((vals + stds).max())
        ax.barh(y_pos, vals, xerr=stds, color=warna, height=0.58, error_kw={"ecolor": WARNA_GELAP_HEX, "capsize": 3}, zorder=3)
        for idx_y, (v, s) in enumerate(zip(vals, stds)):
            ax.text(v + s + max_x * 0.03, idx_y, fmt_id(v, 4), va="center", ha="left", fontsize=8.5, color=WARNA_GELAP_HEX)
        ax.set_yticks(y_pos)
        ax.set_yticklabels(df_sub["Fitur"], fontsize=8.8, color=WARNA_GELAP_HEX)
        ax.set_xlim(0, max_x * 1.32)
        ax.set_xlabel(xlabel, fontsize=9, color=WARNA_GELAP_HEX)
        ax.set_title(judul_sub, fontsize=10, fontweight="bold", color=WARNA_GELAP_HEX, pad=8)
        ax.grid(axis="x", linestyle="--", linewidth=0.5, alpha=0.55, zorder=0)

    fig.tight_layout()

    rows_imp = [
        [
            str(r["Fitur"]),
            str(r["Fitur_Kode"]),
            fmt_mean_std(r["MDI (Gini)"], r["MDI std"], 4, ""),
            fmt_mean_std(r["Permutation (ΔF1 macro)"], r["Permutation std"], 4, "")
            if not np.isnan(r["Permutation (ΔF1 macro)"])
            else "—",
        ]
        for _, r in df_imp.iterrows()
    ]

    story = [
        _blok_keterangan(
            styles,
            [
                "<b>Algoritma:</b> Random Forest",
                f"<b>Skema Penyeimbangan:</b> {_format_ket_skema(meta['skema_utama'])}",
                f"<b>Evaluasi:</b> Stratified {fmt_int(meta['k_folds'])}-Fold CV (Permutation dievaluasi pada data uji tiap fold)",
            ],
        ),
        Spacer(1, 0.35 * cm),
        Paragraph("Grafik Feature Importance Random Forest", styles["h2"]),
        _fig_to_image(fig, width_cm=17.0),
        Spacer(1, 0.3 * cm),
        Paragraph(f"Tabel Nilai Feature Importance ({meta['skema_utama']})", styles["h2"]),
        _tabel_standar(
            ["Fitur", "Kode", "MDI (Gini)", "Permutation (ΔF1 macro)"],
            rows_imp,
            [5.4 * cm, 3.0 * cm, 4.3 * cm, 4.3 * cm],
            styles,
            right_align_cols={2, 3},
        ),
        Spacer(1, 0.25 * cm),
        _blok_interpretasi(styles, interpretasi_teks),
    ]
    return _render_pdf(buf, doc, story, header_info)


# =====================================================================
# 5. PDF HALAMAN ANALISIS TAMBAHAN
# =====================================================================
def bangun_pdf_analisis_tambahan(
    meta: dict,
    rf_row: pd.Series,
    ablasi: dict,
    df_bulan: pd.DataFrame,
    interpretasi_ablasi: str,
    interpretasi_bulan: str,
) -> bytes:
    """Membangun PDF halaman Analisis Tambahan (ablasi tanpa koordinat + evaluasi per bulan)."""
    _daftarkan_font()
    styles = _buat_styles()
    buf = io.BytesIO()
    doc, header_info = _buat_doc(buf, meta, "Analisis Tambahan: Ablasi & Evaluasi Per Bulan")

    # 1. Grafik Ablasi
    metrik_lbl = ["Accuracy", "F1 (macro)", "Recall Hujan Lebat"]
    dengan_koor = [float(rf_row["Accuracy_mean"]), float(rf_row["F1_macro_mean"]), float(rf_row["Recall_Hujan_Lebat_mean"])]
    tanpa_koor = [float(ablasi["Accuracy_mean"]), float(ablasi["F1_macro_mean"]), float(ablasi["Recall_Lebat_mean"])]

    fig_abl, ax_a = plt.subplots(figsize=(7.6, 3.3))
    x_pos = np.arange(len(metrik_lbl))
    w = 0.34
    b1 = ax_a.bar(x_pos - w / 2, dengan_koor, width=w, color=WARNA_UTAMA_HEX, label="Dengan Koordinat (6 Fitur)", zorder=3)
    b2 = ax_a.bar(x_pos + w / 2, tanpa_koor, width=w, color=WARNA_AKSEN_HEX, label="Tanpa Koordinat (4 Fitur)", zorder=3)
    for bar_set in (b1, b2):
        for bar in bar_set:
            h = bar.get_height()
            ax_a.text(bar.get_x() + bar.get_width() / 2, h + 1.2, fmt_id(h, 2, "%"), ha="center", va="bottom", fontsize=8.5, color=WARNA_GELAP_HEX)
    ax_a.set_xticks(x_pos)
    ax_a.set_xticklabels(metrik_lbl, fontsize=9.2, color=WARNA_GELAP_HEX)
    ax_a.set_ylabel("Skor (%)", fontsize=9.2, color=WARNA_GELAP_HEX)
    ax_a.set_ylim(0, max(dengan_koor) * 1.22)
    ax_a.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.55, zorder=0)
    ax_a.legend(loc="upper center", bbox_to_anchor=(0.5, -0.16), ncol=2, frameon=False, fontsize=8.8)
    fig_abl.tight_layout()

    rows_abl = [
        [
            "Accuracy (%)",
            fmt_mean_std(rf_row["Accuracy_mean"], rf_row["Accuracy_std"], 2, "%"),
            fmt_mean_std(ablasi["Accuracy_mean"], ablasi["Accuracy_std"], 2, "%"),
            fmt_id(ablasi["Accuracy_mean"] - rf_row["Accuracy_mean"], 2, " poin", signed=True),
        ],
        [
            "F1 Macro (%)",
            fmt_mean_std(rf_row["F1_macro_mean"], rf_row["F1_macro_std"], 2, "%"),
            fmt_mean_std(ablasi["F1_macro_mean"], ablasi["F1_macro_std"], 2, "%"),
            fmt_id(ablasi["F1_macro_mean"] - rf_row["F1_macro_mean"], 2, " poin", signed=True),
        ],
        [
            "Recall Hujan Lebat (%)",
            fmt_mean_std(rf_row["Recall_Hujan_Lebat_mean"], rf_row["Recall_Hujan_Lebat_std"], 2, "%"),
            fmt_mean_std(ablasi["Recall_Lebat_mean"], ablasi["Recall_Lebat_std"], 2, "%"),
            fmt_id(ablasi["Recall_Lebat_mean"] - rf_row["Recall_Hujan_Lebat_mean"], 2, " poin", signed=True),
        ],
    ]

    # 2. Grafik Evaluasi Per Bulan
    fig_bln, ax_m = plt.subplots(figsize=(8.0, 3.4))
    for kol, warna, marker in [
        ("Akurasi (%)", WARNA_UTAMA_HEX, "o"),
        ("F1 macro (%)", WARNA_BIRU_HEX, "s"),
        ("Recall Lebat (%)", WARNA_AKSEN_HEX, "^"),
    ]:
        ax_m.plot(df_bulan["Bulan"], df_bulan[kol], marker=marker, linewidth=2.0, markersize=5.5, color=warna, label=kol)
    ax_m.set_ylabel("Skor (%)", fontsize=9.2, color=WARNA_GELAP_HEX)
    ax_m.set_ylim(0, 106)
    ax_m.tick_params(axis="x", labelsize=8.5, rotation=20, colors=WARNA_GELAP_HEX)
    ax_m.tick_params(axis="y", labelsize=8.5, colors=WARNA_GELAP_HEX)
    ax_m.grid(True, linestyle="--", linewidth=0.5, alpha=0.55)
    ax_m.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), ncol=3, frameon=False, fontsize=8.8)
    fig_bln.tight_layout()

    rows_bln = [
        [
            str(r["Bulan"]),
            fmt_int(r["Baris"]),
            fmt_int(r["Kejadian Lebat"]),
            fmt_id(r["Akurasi (%)"], 2, "%"),
            fmt_id(r["F1 macro (%)"], 2, "%"),
            fmt_id(r["Recall Lebat (%)"], 2, "%"),
        ]
        for _, r in df_bulan.iterrows()
    ]

    story = [
        _blok_keterangan(
            styles,
            [
                "<b>Algoritma:</b> Random Forest",
                f"<b>Skema Penyeimbangan:</b> {_format_ket_skema(meta['skema_utama'])}",
                f"<b>Evaluasi:</b> Stratified {fmt_int(meta['k_folds'])}-Fold CV (ablasi &amp; klasifikasi out-of-fold per bulan)",
            ],
        ),
        Spacer(1, 0.3 * cm),
        Paragraph("1. Studi Ablasi Tanpa Koordinat (XLONG &amp; XLAT)", styles["h2"]),
        _fig_to_image(fig_abl, width_cm=16.5),
        Spacer(1, 0.2 * cm),
        _tabel_standar(
            ["Metrik", "Dengan Koordinat (6 Fitur)", "Tanpa Koordinat (4 Fitur)", "Selisih"],
            rows_abl,
            [4.5 * cm, 4.5 * cm, 4.5 * cm, 3.5 * cm],
            styles,
            right_align_cols={1, 2, 3},
        ),
        Spacer(1, 0.2 * cm),
        _blok_interpretasi(styles, interpretasi_ablasi),
        Spacer(1, 0.35 * cm),
        Paragraph("2. Evaluasi Per Bulan (Random Forest Out-of-Fold)", styles["h2"]),
        _fig_to_image(fig_bln, width_cm=16.8),
        Spacer(1, 0.2 * cm),
        _tabel_standar(
            ["Bulan", "Baris", "Kejadian Lebat", "Akurasi (%)", "F1 Macro (%)", "Recall Lebat (%)"],
            rows_bln,
            [2.6 * cm, 2.4 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm, 3.0 * cm],
            styles,
            right_align_cols={1, 2, 3, 4, 5},
        ),
        Spacer(1, 0.2 * cm),
        _blok_interpretasi(styles, interpretasi_bulan),
    ]
    return _render_pdf(buf, doc, story, header_info)
