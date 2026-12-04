# -*- coding: utf-8 -*-
"""
precompute.py
Menjalankan seluruh pipeline komputasi eksperimen dari data/skripsi.py secara offline
dan menyimpan hasilnya ke folder results/ dalam format CSV dan JSON.

Penggunaan:
    python precompute.py          # Jalankan lengkap (termasuk sensitivitas & permutation importance)
    python precompute.py --cepat  # Mode cepat untuk uji coba (tanpa sensitivitas & permutation)
"""

import argparse
import json
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from imblearn.over_sampling import ADASYN, SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline
from scipy.stats import wilcoxon
from sklearn.ensemble import RandomForestClassifier
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.naive_bayes import GaussianNB
from sklearn.preprocessing import LabelEncoder, StandardScaler

warnings.filterwarnings("ignore")

# =====================================================================
# KONFIGURASI (IDENTIK DENGAN data/skripsi.py)
# =====================================================================
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "Dataset_Cuaca_Jateng_242Hari_6Fitur.csv"
RESULTS_DIR = BASE_DIR / "results"

FITUR = ["T2_Celcius", "RH2", "V10", "U10", "XLONG", "XLAT"]
NAMA_FITUR = [
    "Suhu (T2)",
    "Kelembapan (RH2)",
    "Angin Meridional (V10)",
    "Angin Zonal (U10)",
    "Bujur (XLONG)",
    "Lintang (XLAT)",
]
TARGET = "LABEL_CUACA"
SEED = 42
K = 10
RASIO_SMOTE = 0.5
SENSITIVITAS = [0.25, 0.5, 0.75]
UTAMA = "SMOTE -> ADASYN"
SKEMA = ["Tanpa penyeimbang", "SMOTE saja", "ADASYN saja", UTAMA]
METRIK = [
    "Accuracy",
    "Precision (macro)",
    "Recall (macro)",
    "F1 (macro)",
    "Recall Hujan Lebat",
]


def cetak_langkah(nomor: int, total: int, pesan: str) -> None:
    """Menampilkan indikator progres terstruktur di terminal."""
    print(f"\n[{nomor}/{total}] {pesan}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Pra-komputasi hasil eksperimen skripsi KAMAJAYA BRIN ke folder results/."
    )
    parser.add_argument(
        "--cepat",
        action="store_true",
        help="Mode uji coba cepat (melewati analisis sensitivitas rasio dan permutation importance).",
    )
    args = parser.parse_args()

    waktu_mulai = time.time()
    total_langkah = 8 if args.cepat else 10
    langkah = 0

    print("=" * 72)
    print("PRA-KOMPUTASI MODEL KLASIFIKASI CURAH HUJAN HARIAN (KAMAJAYA BRIN)")
    print(f"Mode: {'CEPAT (--cepat)' if args.cepat else 'LENGKAP'}")
    print("=" * 72)

    if not DATA_PATH.exists():
        print(f"GALAT: File dataset tidak ditemukan di {DATA_PATH}", file=sys.stderr)
        sys.exit(1)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    # -----------------------------------------------------------------
    # 1. MEMUAT & MEMFILTER DATA
    # -----------------------------------------------------------------
    langkah += 1
    cetak_langkah(langkah, total_langkah, "Memuat dan membersihkan dataset...")
    df_raw = pd.read_csv(DATA_PATH, parse_dates=["XTIME"])
    total_baris_mentah = int(len(df_raw))
    df = (
        df_raw[df_raw[TARGET] != "Tidak Terdefinisi"]
        .dropna(subset=FITUR + [TARGET])
        .reset_index(drop=True)
    )

    le = LabelEncoder().fit(df[TARGET])
    kelas = le.classes_
    IDX_LEBAT = int(le.transform(["Hujan Lebat"])[0])
    X = df[FITUR].to_numpy()
    y = le.transform(df[TARGET])

    counts = df[TARGET].value_counts()
    props = df[TARGET].value_counts(normalize=True)
    print(f"  Data valid: {len(df):,} baris (dari {total_baris_mentah:,} baris mentah)")
    for kls in ["Cerah", "Hujan Ringan-Sedang", "Hujan Lebat"]:
        cnt = int(counts.get(kls, 0))
        pct = float(props.get(kls, 0.0) * 100)
        print(f"    - {kls}: {cnt:,} ({pct:.2f}%)")
    print(f"  Baseline kelas mayoritas ('{props.idxmax()}'): {props.max() * 100:.2f}%")

    # -----------------------------------------------------------------
    # HELPER PIPELINE (IDENTIK DENGAN skripsi.py)
    # -----------------------------------------------------------------
    def target_lebat(rasio: float):
        """sampling_strategy kustom: Hujan Lebat dinaikkan menjadi rasio x jumlah kelas terbanyak."""

        def f(y_):
            n = np.bincount(y_)
            return {IDX_LEBAT: int(rasio * n.max())}

        return f

    def skema(nama: str, rasio: float | None = None):
        r = RASIO_SMOTE if rasio is None else rasio
        if nama == "Tanpa penyeimbang":
            return []
        if nama == "SMOTE saja":
            return [("smote", SMOTE(random_state=SEED, k_neighbors=5, sampling_strategy="minority"))]
        if nama == "ADASYN saja":
            return [("adasyn", ADASYN(random_state=SEED, n_neighbors=5, sampling_strategy="minority"))]
        if nama == "SMOTE -> ADASYN":
            return [
                ("smote", SMOTE(random_state=SEED, k_neighbors=5, sampling_strategy=target_lebat(r))),
                ("adasyn", ADASYN(random_state=SEED, n_neighbors=5, sampling_strategy="minority")),
            ]
        raise ValueError(nama)

    def buat_model(nama_skema: str, rasio: float | None = None):
        tahap = skema(nama_skema, rasio)
        return {
            "Random Forest": ImbPipeline(
                tahap + [("clf", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1))]
            ),
            "Logistic Regression": ImbPipeline(
                [("scaler", StandardScaler())]
                + tahap
                + [("clf", LogisticRegression(max_iter=1000, random_state=SEED))]
            ),
            "Gaussian Naive Bayes": ImbPipeline(tahap + [("clf", GaussianNB())]),
        }

    FOLDS = list(StratifiedKFold(n_splits=K, shuffle=True, random_state=SEED).split(X, y))

    def jalankan_cv(
        nama_skema: str,
        rasio: float | None = None,
        y_target: np.ndarray | None = None,
        importance: bool = False,
        hitung_permutation: bool = True,
    ):
        yy = y if y_target is None else y_target
        hasil = {n: [] for n in buat_model(nama_skema, rasio)}
        yt = {n: [] for n in hasil}
        yp = {n: [] for n in hasil}
        idx = {n: [] for n in hasil}
        mdi, perm = [], []

        for fold, (itr, ite) in enumerate(FOLDS, start=1):
            for nama, pipe in buat_model(nama_skema, rasio).items():
                pipe.fit(X[itr], yy[itr])
                y_hat = pipe.predict(X[ite])
                y_te = yy[ite]
                hasil[nama].append(
                    {
                        "Fold": fold,
                        "Accuracy": accuracy_score(y_te, y_hat),
                        "Precision (macro)": precision_score(y_te, y_hat, average="macro", zero_division=0),
                        "Recall (macro)": recall_score(y_te, y_hat, average="macro", zero_division=0),
                        "F1 (macro)": f1_score(y_te, y_hat, average="macro", zero_division=0),
                        "Recall Hujan Lebat": recall_score(
                            y_te, y_hat, labels=[IDX_LEBAT], average=None, zero_division=0
                        )[0],
                        "Presisi Hujan Lebat": precision_score(
                            y_te, y_hat, labels=[IDX_LEBAT], average=None, zero_division=0
                        )[0],
                    }
                )
                yt[nama].append(y_te)
                yp[nama].append(y_hat)
                idx[nama].append(ite)
                if importance and nama == "Random Forest":
                    mdi.append(pipe.named_steps["clf"].feature_importances_)
                    if hitung_permutation:
                        perm.append(
                            permutation_importance(
                                pipe,
                                X[ite],
                                y_te,
                                scoring="f1_macro",
                                n_repeats=5,
                                random_state=SEED,
                                n_jobs=-1,
                            ).importances_mean
                        )
            label_r = "" if rasio is None else f" r={rasio}"
            print(f"  [{nama_skema}{label_r}] fold {fold:>2}/{K} selesai", flush=True)

        return hasil, yt, yp, idx, np.array(mdi), np.array(perm)

    # -----------------------------------------------------------------
    # 2. DATA LATIH FOLD 1 SEBELUM/SESUDAH PENYEIMBANGAN
    # -----------------------------------------------------------------
    langkah += 1
    cetak_langkah(langkah, total_langkah, "Menghitung statistik penyeimbangan Fold 1...")
    itr0 = FOLDS[0][0]
    Xt, yt0 = X[itr0], y[itr0]
    X1, y1 = SMOTE(
        random_state=SEED, k_neighbors=5, sampling_strategy=target_lebat(RASIO_SMOTE)
    ).fit_resample(Xt, yt0)
    X2, y2 = ADASYN(random_state=SEED, n_neighbors=5, sampling_strategy="minority").fit_resample(X1, y1)

    def bincount_dict(yy: np.ndarray) -> dict[str, int]:
        counts_arr = np.bincount(yy, minlength=len(kelas))
        d = {str(kelas[i]): int(counts_arr[i]) for i in range(len(kelas))}
        d["Total"] = int(len(yy))
        return d

    fold1_data = {
        "rasio_smote": RASIO_SMOTE,
        "tahapan": [
            {"tahap": "Sebelum penyeimbangan", **bincount_dict(yt0)},
            {"tahap": f"Setelah SMOTE (r={RASIO_SMOTE})", **bincount_dict(y1)},
            {"tahap": "Setelah SMOTE + ADASYN", **bincount_dict(y2)},
        ],
        "sintetis_smote": int((y1 == IDX_LEBAT).sum() - (yt0 == IDX_LEBAT).sum()),
        "sintetis_adasyn": int((y2 == IDX_LEBAT).sum() - (y1 == IDX_LEBAT).sum()),
    }
    print(f"  Fold 1 Hujan Lebat: {bincount_dict(yt0)['Hujan Lebat']} -> {bincount_dict(y1)['Hujan Lebat']} -> {bincount_dict(y2)['Hujan Lebat']}")

    # -----------------------------------------------------------------
    # 3. STRATIFIED 10-FOLD CV UNTUK 4 SKEMA PENYEIMBANGAN
    # -----------------------------------------------------------------
    langkah += 1
    cetak_langkah(langkah, total_langkah, f"Menjalankan Stratified {K}-Fold CV untuk 4 skema...")
    semua = {}
    for sk in SKEMA:
        print(f"\n  >>> Skema: {sk}")
        semua[sk] = jalankan_cv(
            sk,
            importance=(sk == UTAMA),
            hitung_permutation=(not args.cepat),
        )
    skor, y_true_all, y_pred_all, idx_all, imp_mdi, imp_perm = semua[UTAMA]

    # -----------------------------------------------------------------
    # 4. RINGKASAN METRIK & SKOR PER FOLD (UTAMA: SMOTE -> ADASYN)
    # -----------------------------------------------------------------
    langkah += 1
    cetak_langkah(langkah, total_langkah, "Menyusun ringkasan metrik dan uji Wilcoxon...")
    ringkasan_rows = []
    skor_fold_rows = []
    for nama, h in skor.items():
        d = pd.DataFrame(h)
        ringkasan_rows.append(
            {
                "Algoritma": nama,
                "Accuracy_mean": float(d["Accuracy"].mean() * 100),
                "Accuracy_std": float(d["Accuracy"].std() * 100),
                "Precision_macro_mean": float(d["Precision (macro)"].mean() * 100),
                "Precision_macro_std": float(d["Precision (macro)"].std() * 100),
                "Recall_macro_mean": float(d["Recall (macro)"].mean() * 100),
                "Recall_macro_std": float(d["Recall (macro)"].std() * 100),
                "F1_macro_mean": float(d["F1 (macro)"].mean() * 100),
                "F1_macro_std": float(d["F1 (macro)"].std() * 100),
                "Recall_Hujan_Lebat_mean": float(d["Recall Hujan Lebat"].mean() * 100),
                "Recall_Hujan_Lebat_std": float(d["Recall Hujan Lebat"].std() * 100),
                "Presisi_Hujan_Lebat_mean": float(d["Presisi Hujan Lebat"].mean()),
                "Presisi_Hujan_Lebat_std": float(d["Presisi Hujan Lebat"].std()),
                "Presisi_Hujan_Lebat_pct_mean": float(d["Presisi Hujan Lebat"].mean() * 100),
                "Presisi_Hujan_Lebat_pct_std": float(d["Presisi Hujan Lebat"].std() * 100),
            }
        )
        for row in h:
            skor_fold_rows.append(
                {
                    "Algoritma": nama,
                    "Fold": int(row["Fold"]),
                    "Accuracy": float(row["Accuracy"] * 100),
                    "Precision (macro)": float(row["Precision (macro)"] * 100),
                    "Recall (macro)": float(row["Recall (macro)"] * 100),
                    "F1 (macro)": float(row["F1 (macro)"] * 100),
                    "Recall Hujan Lebat": float(row["Recall Hujan Lebat"] * 100),
                    "Presisi Hujan Lebat": float(row["Presisi Hujan Lebat"] * 100),
                }
            )

    df_ringkasan = pd.DataFrame(ringkasan_rows)
    df_skor_fold = pd.DataFrame(skor_fold_rows)

    # Wilcoxon antar algoritma
    f1 = {n: pd.DataFrame(h)["F1 (macro)"].to_numpy() for n, h in skor.items()}
    urut = sorted(f1, key=lambda n: f1[n].mean(), reverse=True)
    wilcoxon_algo = []
    for a, b in [(urut[0], urut[1]), (urut[0], urut[2]), (urut[1], urut[2])]:
        res_w = wilcoxon(f1[a], f1[b])
        wilcoxon_algo.append(
            {
                "algoritma_a": a,
                "algoritma_b": b,
                "mean_a_pct": float(f1[a].mean() * 100),
                "mean_b_pct": float(f1[b].mean() * 100),
                "selisih_poin": float(np.mean(f1[a] - f1[b]) * 100),
                "statistic": float(res_w.statistic),
                "p_value": float(res_w.pvalue),
                "signifikan": bool(res_w.pvalue < 0.05),
            }
        )

    # Perbandingan 4 skema x 3 algoritma
    baris_skema = []
    for sk, (h, *_r) in semua.items():
        for nama, hh in h.items():
            d = pd.DataFrame(hh)
            baris_skema.append(
                {
                    "Skema": sk,
                    "Algoritma": nama,
                    "Accuracy": float(d["Accuracy"].mean() * 100),
                    "Accuracy_std": float(d["Accuracy"].std() * 100),
                    "F1 (macro)": float(d["F1 (macro)"].mean() * 100),
                    "F1_macro_std": float(d["F1 (macro)"].std() * 100),
                    "Recall Hujan Lebat": float(d["Recall Hujan Lebat"].mean() * 100),
                    "Recall_Hujan_Lebat_std": float(d["Recall Hujan Lebat"].std() * 100),
                    "Presisi Hujan Lebat": float(d["Presisi Hujan Lebat"].mean()),
                    "Presisi_Hujan_Lebat_pct": float(d["Presisi Hujan Lebat"].mean() * 100),
                }
            )
    df_perbandingan_skema = pd.DataFrame(baris_skema)

    # Wilcoxon RF antar skema
    fr = {sk: pd.DataFrame(semua[sk][0]["Random Forest"])["F1 (macro)"].to_numpy() for sk in SKEMA}
    wilcoxon_skema = []
    for sk in SKEMA[:-1]:
        res_w = wilcoxon(fr[UTAMA], fr[sk])
        wilcoxon_skema.append(
            {
                "skema_utama": UTAMA,
                "skema_pembanding": sk,
                "mean_utama_pct": float(fr[UTAMA].mean() * 100),
                "mean_pembanding_pct": float(fr[sk].mean() * 100),
                "selisih_poin": float(np.mean(fr[UTAMA] - fr[sk]) * 100),
                "statistic": float(res_w.statistic),
                "p_value": float(res_w.pvalue),
                "signifikan": bool(res_w.pvalue < 0.05),
            }
        )

    wilcoxon_data = {
        "peringkat_f1_macro": [
            {"algoritma": n, "f1_macro_mean": float(f1[n].mean() * 100)} for n in urut
        ],
        "antar_algoritma": wilcoxon_algo,
        "rf_antar_skema": wilcoxon_skema,
    }

    # -----------------------------------------------------------------
    # 5. SENSITIVITAS RASIO SMOTE (DILEWATI JIKA --cepat)
    # -----------------------------------------------------------------
    sen_rows = []
    if not args.cepat:
        langkah += 1
        cetak_langkah(langkah, total_langkah, "Menjalankan analisis sensitivitas rasio SMOTE (0.25, 0.5, 0.75)...")
        for r in SENSITIVITAS:
            print(f"\n  >>> Rasio SMOTE tahap 1 = {r}")
            h, *_ = jalankan_cv(UTAMA, rasio=r)
            for nama, hh in h.items():
                d = pd.DataFrame(hh)
                sen_rows.append(
                    {
                        "Rasio SMOTE": float(r),
                        "Algoritma": nama,
                        "Accuracy": float(d["Accuracy"].mean() * 100),
                        "Accuracy_std": float(d["Accuracy"].std() * 100),
                        "F1 (macro)": float(d["F1 (macro)"].mean() * 100),
                        "F1_macro_std": float(d["F1 (macro)"].std() * 100),
                        "Recall Hujan Lebat": float(d["Recall Hujan Lebat"].mean() * 100),
                        "Recall_Hujan_Lebat_std": float(d["Recall Hujan Lebat"].std() * 100),
                        "Presisi Hujan Lebat": float(d["Presisi Hujan Lebat"].mean()),
                        "Presisi_Hujan_Lebat_pct": float(d["Presisi Hujan Lebat"].mean() * 100),
                    }
                )
        df_sensitivitas = pd.DataFrame(sen_rows)
    else:
        df_sensitivitas = pd.DataFrame(
            columns=[
                "Rasio SMOTE",
                "Algoritma",
                "Accuracy",
                "Accuracy_std",
                "F1 (macro)",
                "F1_macro_std",
                "Recall Hujan Lebat",
                "Recall_Hujan_Lebat_std",
                "Presisi Hujan Lebat",
                "Presisi_Hujan_Lebat_pct",
            ]
        )

    # -----------------------------------------------------------------
    # 6. UJI KEBOCORAN: LABEL DIACAK
    # -----------------------------------------------------------------
    langkah += 1
    cetak_langkah(langkah, total_langkah, "Menjalankan uji kebocoran dengan label diacak...")
    rng = np.random.default_rng(SEED)
    h_acak, *_ = jalankan_cv(UTAMA, y_target=rng.permutation(y))
    f1_acak = float(np.mean([r["F1 (macro)"] for r in h_acak["Random Forest"]]))
    detail_acak = []
    for nama, hh in h_acak.items():
        d = pd.DataFrame(hh)
        detail_acak.append(
            {
                "algoritma": nama,
                "accuracy_mean_pct": float(d["Accuracy"].mean() * 100),
                "accuracy_std_pct": float(d["Accuracy"].std() * 100),
                "f1_macro_mean_pct": float(d["F1 (macro)"].mean() * 100),
                "f1_macro_std_pct": float(d["F1 (macro)"].std() * 100),
                "recall_lebat_mean_pct": float(d["Recall Hujan Lebat"].mean() * 100),
                "recall_lebat_std_pct": float(d["Recall Hujan Lebat"].std() * 100),
            }
        )
    uji_label_acak = {
        "skema": UTAMA,
        "f1_macro_rf_pct": float(f1_acak * 100),
        "wajar": bool(f1_acak < 0.40),
        "akurasi_tertinggi_semua_skema_pct": float(df_perbandingan_skema["Accuracy"].max()),
        "detail_algoritma": detail_acak,
    }
    print(f"  Uji label acak (RF): F1 macro = {f1_acak * 100:.2f}%")

    # -----------------------------------------------------------------
    # 7. CLASSIFICATION REPORT & CONFUSION MATRIX GABUNGAN
    # -----------------------------------------------------------------
    langkah += 1
    cetak_langkah(langkah, total_langkah, "Menghitung confusion matrix dan classification report gabungan (4 skema × 3 algoritma)...")
    URUTAN_ORDINAL = ["Cerah", "Hujan Ringan-Sedang", "Hujan Lebat"]
    ordinal_idx = [int(le.transform([k])[0]) for k in URUTAN_ORDINAL]

    cm_by_skema = {}
    cr_by_skema = {}
    for sk in SKEMA:
        sk_skor, sk_yt, sk_yp, *_ = semua[sk]
        cm_by_skema[sk] = {}
        cr_by_skema[sk] = {}
        for nama in sk_skor:
            yt_ = np.concatenate(sk_yt[nama])
            yp_ = np.concatenate(sk_yp[nama])
            cm = confusion_matrix(yt_, yp_, labels=ordinal_idx)
            cm_by_skema[sk][nama] = cm.tolist()
            cr_by_skema[sk][nama] = classification_report(
                yt_,
                yp_,
                labels=ordinal_idx,
                target_names=URUTAN_ORDINAL,
                output_dict=True,
                zero_division=0,
            )

    confusion_data = {
        "kelas": URUTAN_ORDINAL,
        "matrices": cm_by_skema[UTAMA],
        "by_skema": cm_by_skema,
    }
    cr_data = {
        **cr_by_skema[UTAMA],
        "by_skema": cr_by_skema,
    }

    # -----------------------------------------------------------------
    # 8. FEATURE IMPORTANCE RANDOM FOREST (MDI & PERMUTATION)
    # -----------------------------------------------------------------
    langkah += 1
    cetak_langkah(langkah, total_langkah, "Menyusun feature importance Random Forest...")
    if not args.cepat and len(imp_perm) > 0:
        perm_mean = imp_perm.mean(0)
        perm_std = imp_perm.std(0)
    else:
        perm_mean = np.full(len(FITUR), np.nan)
        perm_std = np.full(len(FITUR), np.nan)

    df_imp = (
        pd.DataFrame(
            {
                "Fitur_Kode": FITUR,
                "Fitur": NAMA_FITUR,
                "MDI (Gini)": imp_mdi.mean(0),
                "MDI std": imp_mdi.std(0),
                "Permutation (ΔF1 macro)": perm_mean,
                "Permutation std": perm_std,
            }
        )
        .sort_values("MDI (Gini)", ascending=False)
        .reset_index(drop=True)
    )

    # -----------------------------------------------------------------
    # 9. ANALISIS TAMBAHAN: ABLASI TANPA KOORDINAT & EVALUASI PER BULAN
    # -----------------------------------------------------------------
    langkah += 1
    cetak_langkah(langkah, total_langkah, "Menjalankan ablasi tanpa XLONG/XLAT dan evaluasi per bulan...")
    fitur_non_koor = [f for f in FITUR if f not in ("XLONG", "XLAT")]
    Xs = df[fitur_non_koor].to_numpy()
    b = []
    for fold, (itr, ite) in enumerate(FOLDS, start=1):
        m = ImbPipeline(
            skema(UTAMA) + [("clf", RandomForestClassifier(n_estimators=100, random_state=SEED, n_jobs=-1))]
        ).fit(Xs[itr], y[itr])
        p_ = m.predict(Xs[ite])
        b.append(
            [
                accuracy_score(y[ite], p_),
                f1_score(y[ite], p_, average="macro"),
                recall_score(y[ite], p_, labels=[IDX_LEBAT], average=None)[0],
                precision_score(y[ite], p_, labels=[IDX_LEBAT], average=None, zero_division=0)[0],
            ]
        )
        print(f"  [Ablasi tanpa koordinat] fold {fold:>2}/{K} selesai", flush=True)
    b = np.array(b)
    b[:, :3] *= 100

    ablasi_data = {
        "fitur_digunakan": fitur_non_koor,
        "Accuracy_mean": float(b[:, 0].mean()),
        "Accuracy_std": float(b[:, 0].std(ddof=1)),
        "F1_macro_mean": float(b[:, 1].mean()),
        "F1_macro_std": float(b[:, 1].std(ddof=1)),
        "Recall_Lebat_mean": float(b[:, 2].mean()),
        "Recall_Lebat_std": float(b[:, 2].std(ddof=1)),
        "Presisi_Lebat_mean": float(b[:, 3].mean()),
        "Presisi_Lebat_std": float(b[:, 3].std(ddof=1)),
        "Presisi_Lebat_pct_mean": float(b[:, 3].mean() * 100),
    }
    print(f"  Ablasi tanpa koordinat: Akurasi = {ablasi_data['Accuracy_mean']:.2f}% | F1 macro = {ablasi_data['F1_macro_mean']:.2f}%")

    # Hasil klasifikasi out-of-fold RF dan evaluasi per bulan
    pred = np.zeros(len(y), int)
    for ite, yp_ in zip(idx_all["Random Forest"], y_pred_all["Random Forest"]):
        pred[ite] = yp_
    df_oof = df[["XTIME", "XLONG", "XLAT", "T2_Celcius", "RH2", "V10", "U10"]].copy()
    if "TOTAL_HUJAN_MM" in df.columns:
        df_oof["TOTAL_HUJAN_MM"] = df["TOTAL_HUJAN_MM"]
    df_oof["AKTUAL"] = df[TARGET]
    df_oof["KLASIFIKASI_RF"] = le.inverse_transform(pred)

    df_tmp = df.copy()
    df_tmp["pred"] = pred
    df_tmp["bulan"] = df_tmp["XTIME"].dt.to_period("M").astype(str)
    rows_bulan = []
    for bln, g in df_tmp.groupby("bulan"):
        yt_ = le.transform(g[TARGET])
        nl = int((yt_ == IDX_LEBAT).sum())
        rows_bulan.append(
            {
                "Bulan": str(bln),
                "Baris": int(len(g)),
                "Kejadian Lebat": nl,
                "Recall Lebat (%)": float(
                    recall_score(yt_, g["pred"], labels=[IDX_LEBAT], average=None, zero_division=0)[0] * 100
                )
                if nl
                else np.nan,
                "Akurasi (%)": float(accuracy_score(yt_, g["pred"]) * 100),
                "F1 macro (%)": float(f1_score(yt_, g["pred"], average="macro", zero_division=0) * 100),
            }
        )
    df_bulan = pd.DataFrame(rows_bulan)

    # -----------------------------------------------------------------
    # 10. SIMPAN SEMUA HASIL KE FOLDER results/
    # -----------------------------------------------------------------
    langkah += 1
    cetak_langkah(langkah, total_langkah, "Menyimpan seluruh berkas hasil ke folder results/...")
    elapsed = time.time() - waktu_mulai

    distribusi_list = []
    for kls in ["Cerah", "Hujan Ringan-Sedang", "Hujan Lebat"]:
        cnt = int(counts.get(kls, 0))
        pct = float(props.get(kls, 0.0) * 100)
        distribusi_list.append({"kelas": kls, "jumlah": cnt, "persentase": pct})

    metadata = {
        "judul": "Komparasi Algoritma Machine Learning untuk Klasifikasi Multikelas Curah Hujan Harian pada Data Luaran KAMAJAYA BRIN",
        "total_baris": int(len(df)),
        "total_baris_mentah": total_baris_mentah,
        "jumlah_hari": int(df["XTIME"].nunique()),
        "tanggal_mulai": str(df["XTIME"].min().date()),
        "tanggal_akhir": str(df["XTIME"].max().date()),
        "jumlah_piksel": int(df[["XLONG", "XLAT"]].drop_duplicates().shape[0]),
        "distribusi_kelas": distribusi_list,
        "kelas_urut_encoder": [str(c) for c in kelas],
        "kelas_ordinal": URUTAN_ORDINAL,
        "idx_lebat": IDX_LEBAT,
        "baseline_kelas": str(props.idxmax()),
        "baseline_akurasi_pct": float(props.max() * 100),
        "fitur": FITUR,
        "nama_fitur": NAMA_FITUR,
        "seed": SEED,
        "k_folds": K,
        "rasio_smote": RASIO_SMOTE,
        "skema_utama": UTAMA,
        "daftar_skema": SKEMA,
        "sensitivitas_rasio": [] if args.cepat else SENSITIVITAS,
        "mode_cepat": bool(args.cepat),
        "waktu_komputasi_detik": round(elapsed, 2),
    }

    old_oof = RESULTS_DIR / "oof_prediksi_rf.csv"
    if old_oof.exists():
        old_oof.unlink()

    (RESULTS_DIR / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    df_ringkasan.to_csv(RESULTS_DIR / "ringkasan_metrik.csv", index=False)
    df_skor_fold.to_csv(RESULTS_DIR / "skor_per_fold.csv", index=False)
    (RESULTS_DIR / "wilcoxon.json").write_text(json.dumps(wilcoxon_data, indent=2), encoding="utf-8")
    df_perbandingan_skema.to_csv(RESULTS_DIR / "perbandingan_skema.csv", index=False)
    df_sensitivitas.to_csv(RESULTS_DIR / "sensitivitas_rasio.csv", index=False)
    (RESULTS_DIR / "uji_label_acak.json").write_text(json.dumps(uji_label_acak, indent=2), encoding="utf-8")
    (RESULTS_DIR / "confusion_matrix.json").write_text(json.dumps(confusion_data, indent=2), encoding="utf-8")
    (RESULTS_DIR / "classification_report.json").write_text(json.dumps(cr_data, indent=2), encoding="utf-8")
    df_imp.to_csv(RESULTS_DIR / "feature_importance.csv", index=False)
    (RESULTS_DIR / "ablasi_tanpa_koordinat.json").write_text(json.dumps(ablasi_data, indent=2), encoding="utf-8")
    df_bulan.to_csv(RESULTS_DIR / "evaluasi_per_bulan.csv", index=False)
    (RESULTS_DIR / "fold1_resampling.json").write_text(json.dumps(fold1_data, indent=2), encoding="utf-8")
    df_oof.to_csv(RESULTS_DIR / "oof_klasifikasi_rf.csv", index=False)

    print("\n" + "=" * 72)
    print(f"SELESAI dalam {elapsed:.1f} detik! Semua berkas tersimpan di: {RESULTS_DIR}")
    print("Ringkasan Verifikasi Cepat:")
    rf_row = df_ringkasan[df_ringkasan["Algoritma"] == "Random Forest"].iloc[0]
    lr_row = df_ringkasan[df_ringkasan["Algoritma"] == "Logistic Regression"].iloc[0]
    gnb_row = df_ringkasan[df_ringkasan["Algoritma"] == "Gaussian Naive Bayes"].iloc[0]
    print(f"  - Total baris: {metadata['total_baris']:,} | Baseline: {metadata['baseline_akurasi_pct']:.2f}%")
    print(f"  - RF  : Acc {rf_row['Accuracy_mean']:.2f} ± {rf_row['Accuracy_std']:.2f}% | F1 {rf_row['F1_macro_mean']:.2f} ± {rf_row['F1_macro_std']:.2f}% | Rec Lebat {rf_row['Recall_Hujan_Lebat_mean']:.2f}%")
    print(f"  - LR  : F1 {lr_row['F1_macro_mean']:.2f}%")
    print(f"  - GNB : F1 {gnb_row['F1_macro_mean']:.2f}%")
    w_rf_lr = [w for w in wilcoxon_algo if w["algoritma_a"] == "Random Forest" and w["algoritma_b"] == "Logistic Regression"][0]
    print(f"  - Wilcoxon RF vs LR: {w_rf_lr['selisih_poin']:+.2f} poin, p = {w_rf_lr['p_value']:.4f}")
    print(f"  - Ablasi tanpa koordinat: Akurasi {ablasi_data['Accuracy_mean']:.2f}%")
    print(f"  - Uji label acak: F1 macro {uji_label_acak['f1_macro_rf_pct']:.2f}%")
    print("=" * 72)


if __name__ == "__main__":
    main()
