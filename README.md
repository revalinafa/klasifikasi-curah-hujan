# Dashboard Visualisasi Hasil Skripsi — Klasifikasi Curah Hujan Harian KAMAJAYA BRIN

Aplikasi web interaktif berbasis **Streamlit** untuk menampilkan seluruh hasil eksperimen skripsi:

> **"Komparasi Algoritma Machine Learning untuk Klasifikasi Multikelas Curah Hujan Harian pada Data Luaran KAMAJAYA BRIN"**
>
> Peneliti: **Revalina Fidiya Anugrah** (NIM: H1D023011)  
> Dosen Pembimbing I: **Ir. Swahesti Puspita Rahayu, S.Kom., M.T.**  
> Dosen Pembimbing II: **Moeng Sakmar, S.Kom., M.Kom.**

---

## Arsitektur Proyek

Aplikasi ini sengaja dipisahkan menjadi **dua bagian** agar website cepat dibuka dan tidak mengulang komputasi berat setiap kali pengunjung membuka halaman:

1. **`precompute.py`** — Dijalankan **satu kali** secara lokal di komputer. Mengambil seluruh logika model, pipeline penyeimbangan `SMOTE -> ADASYN`, seed (`42`), dan metrik evaluasi dari `data/skripsi.py` tanpa mengubah logika penelitian, lalu menyimpan seluruh hasilnya ke folder `results/`.
2. **`app.py`** — Website Streamlit dengan 11 halaman interaktif yang **hanya membaca** file dari `results/` dan `data/` menggunakan `@st.cache_data` (serta `@st.cache_resource` khusus untuk model demo di halaman *Demo Klasifikasi*).

### Struktur Folder

```text
skripsi/
├── .streamlit/
│   └── config.toml          # Pengaturan tema hijau & tampilan Streamlit
├── assets/
│   ├── logo.svg             # Logo vektor sederhana buatan sendiri
│   └── logo.png             # Ikon halaman 64x64 untuk Streamlit
├── data/
│   ├── Dataset_Cuaca_Jateng_242Hari_6Fitur.csv
│   ├── jawa_tengah.geojson
│   └── skripsi.py           # File sumber kebenaran (tidak diubah)
├── results/                 # Hasil pra-komputasi (CSV & JSON) dari precompute.py
├── .gitignore               # Mengecualikan .venv, cache, dan secrets
├── app.py                   # Aplikasi utama Streamlit (11 halaman)
├── precompute.py            # Skrip pra-komputasi offline
├── requirements.txt         # Daftar pustaka Python dengan versi terpin
└── README.md                # Panduan lengkap ini
```

---

## Asumsi yang Diambil

- **Kesesuaian versi Python & pustaka**: Target lingkungan deploy di Streamlit Community Cloud adalah **Python 3.11** (dipilih pada menu *Advanced settings* saat deploy). Versi pustaka di `requirements.txt` (`scikit-learn==1.7.2`, `imbalanced-learn==0.14.2`, `numpy==2.2.6`, `pandas==2.3.3`, `scipy==1.15.3`, `streamlit==1.65.0`, `plotly==7.2.0`, `tabulate==0.10.0`) kompatibel penuh dengan Python 3.11 dan mempertahankan hasil angka identik dengan `data/skripsi.py`.
- **Folder `results/` ikut disimpan di GitHub**: Karena hasil `precompute.py` berukuran ringkas (~2–3 MB) dan agar Streamlit Community Cloud tidak perlu menjalankan komputasi ulang yang berat, folder `results/` tidak dimasukkan ke `.gitignore` dan ikut diunggah ke GitHub.
- **Urutan fitur pada Demo Klasifikasi**: Form menampilkan input `T2_Celcius`, `RH2`, `U10`, `V10`, `XLONG`, `XLAT`, namun secara internal tetap disusun mengikuti urutan pelatihan pada `skripsi.py`, yaitu `["T2_Celcius", "RH2", "V10", "U10", "XLONG", "XLAT"]`.
- **Peta tanpa token**: Seluruh peta menggunakan gaya peta publik (`carto-positron` atau `open-street-map`) di Plotly sehingga tidak memerlukan API key atau token Mapbox apa pun.

---

## (a) Cara Memasang Python 3.11 dan Dependensi (Windows)

### 1. Memasang Python 3.11
1. Buka situs resmi Python: [https://www.python.org/downloads/release/python-3119/](https://www.python.org/downloads/release/python-3119/) (atau versi Python 3.11.x terbaru).
2. Gulir ke bawah ke bagian **Files**, lalu unduh **Windows installer (64-bit)**.
3. Jalankan file `.exe` hasil unduhan.
4. **PENTING:** Sebelum mengklik *Install Now*, centang kotak **"Add python.exe to PATH"** di bagian paling bawah jendela installer!
5. Klik **Install Now** dan tunggu hingga muncul pesan *Setup was successful*.

### 2. Memasang Dependensi Proyek
1. Buka folder proyek `skripsi` di File Explorer.
2. Klik pada bilah alamat folder (address bar) di bagian atas File Explorer, ketik `cmd`, lalu tekan **Enter** untuk membuka Command Prompt langsung di folder proyek.
3. Ketik perintah berikut satu per satu (tekan **Enter** setelah tiap baris):

```bat
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Tunggu hingga seluruh pustaka selesai terpasang. Jika sudah muncul tanda `(.venv)` di awal baris Command Prompt, artinya lingkungan Python proyek sudah siap.

---

## (b) Cara Menjalankan `precompute.py` lalu `app.py`

Pastikan Anda berada di dalam folder proyek dengan `(.venv)` aktif (jika jendela Command Prompt sempat ditutup, buka lagi seperti langkah di atas lalu ketik `.venv\Scripts\activate`).

### 1. Menjalankan Pra-Komputasi (`precompute.py`)
Jalankan perintah berikut **satu kali saja** untuk menghasilkan seluruh file di folder `results/`:

```bat
python precompute.py
```

Proses lengkap biasanya memakan waktu sekitar **2–4 menit** tergantung kecepatan komputer, dan progres tiap fold akan tampil di layar.

> **Tips uji coba cepat:** Jika hanya ingin mencoba alur program secara cepat (melewati sensitivitas rasio dan *permutation importance*), Anda dapat menjalankan:
> ```bat
> python precompute.py --cepat
> ```
> Namun untuk hasil akhir skripsi dan publikasi website, selalu jalankan `python precompute.py` (tanpa `--cepat`).

### 2. Menjalankan Website Lokal (`app.py`)
Setelah `precompute.py` selesai dan muncul pesan `SELESAI`, jalankan website dengan perintah:

```bat
streamlit run app.py
```

Browser (Chrome/Edge) akan terbuka otomatis ke alamat `http://localhost:8501`. Untuk menghentikan aplikasi, kembali ke jendela Command Prompt dan tekan tombol **`Ctrl + C`**.

---

## (c) Langkah Unggah ke GitHub Tanpa Terminal Rumit

Anda dapat memilih **Cara 1 (GitHub Desktop — sangat disarankan)** atau **Cara 2 (Lewat Browser / GitHub Web)**.

### Cara 1: Menggunakan GitHub Desktop (Disarankan)
1. Unduh dan pasang **GitHub Desktop** dari [https://desktop.github.com/](https://desktop.github.com/), lalu masuk (*Sign in*) dengan akun GitHub Anda.
2. Klik menu **File → Add Local Repository...** (atau **Create a New Repository**).
3. Arahkan ke folder proyek `skripsi` Anda.
   - Jika muncul pesan *"This directory does not appear to be a Git repository"*, klik tautan **"create a repository"** di pesan tersebut, isi nama repository (misal: `skripsi-klasifikasi-hujan-kamajaya`), biarkan pilihan lain standar, lalu klik **Create Repository**.
4. Periksa daftar file di panel kiri (*Changes*). Pastikan file penting berikut ikut tercentang:
   - `app.py`, `precompute.py`, `requirements.txt`, `README.md`, `.gitignore`
   - `.streamlit/config.toml`
   - Seluruh isi folder `assets/`, `data/`, dan `results/`
   - *(Folder `.venv/` otomatis disembunyikan oleh `.gitignore` sehingga tidak ikut terunggah.)*
5. Di kotak kiri bawah (*Summary*), ketik pesan singkat misalnya: `Upload aplikasi Streamlit dan hasil precompute`.
6. Klik tombol biru **Commit to main**.
7. Klik tombol **Publish repository** di bagian atas. Anda dapat mencentang atau mengosongkan *Keep this code private* (disarankan **kosongkan / Public** agar Streamlit Community Cloud gratis mudah mengaksesnya), lalu klik **Publish repository**.

### Cara 2: Menggunakan GitHub Web (Browser)
1. Masuk ke [https://github.com](https://github.com), klik tombol **+** di kanan atas → **New repository**.
2. Beri nama repository (misal: `skripsi-klasifikasi-hujan-kamajaya`), pilih **Public**, lalu klik **Create repository**.
3. Klik tautan **uploading an existing file**.
4. **Penting:** Jangan unggah folder `.venv` atau `__pycache__`. Seret (*drag & drop*) file dan folder berikut dari File Explorer ke browser:
   - `app.py`, `precompute.py`, `requirements.txt`, `README.md`, `.gitignore`
   - Folder `data/`, folder `results/`, dan folder `.streamlit/`
   *(Catatan: Jika upload lewat web tidak menjaga struktur folder `.streamlit/`, buat file secara manual di GitHub dengan klik **Add file → Create new file**, ketik nama `.streamlit/config.toml`, lalu salin isinya.)*
5. Klik **Commit changes**.

---

## (d) Langkah Deploy ke Streamlit Community Cloud

1. Buka [https://share.streamlit.io/](https://share.streamlit.io/) dan masuk menggunakan tombol **Continue with GitHub**.
2. Klik tombol **Create app** (atau **New app**) di pojok kanan atas.
3. Pilih **Deploy a public app from GitHub** (atau pilih repository dari daftar).
4. Isi formulir berikut:
   - **Repository**: pilih repository Anda (misal `username/skripsi-klasifikasi-hujan-kamajaya`)
   - **Branch**: `main`
   - **Main file path**: `app.py`
5. Klik **Advanced settings...** di bawah formulir, lalu ubah **Python version** menjadi **`3.11`**, dan klik **Save**.
6. Klik **Deploy!** dan tunggu proses pemasangan paket selesai (sekitar 2–5 menit).
7. Setelah selesai, aplikasi Anda siap diakses melalui tautan publik `https://...streamlit.app` dan dapat dibuka di laptop maupun HP.

---

## (e) Pemecahan Masalah Umum

| Masalah | Penyebab | Solusi |
| :--- | :--- | :--- |
| Website menampilkan pesan *"Berkas hasil eksperimen di folder `results/` belum tersedia"* | `precompute.py` belum pernah dijalankan atau hasilnya belum ikut terunggah ke GitHub. | Jalankan `python precompute.py` di lokal, lalu unggah folder `results/` ke GitHub. |
| Perintah `python` tidak dikenali di Command Prompt | Saat instalasi Python lupa mencentang *Add python.exe to PATH*. | Pasang ulang Python dan pastikan **Add python.exe to PATH** dicentang, atau coba gunakan `py -3.11`. |
| Gagal saat `pip install -r requirements.txt` di komputer lokal | Versi Python lokal bukan 3.10/3.11 atau internet terputus. | Pastikan menggunakan Python 3.11 (atau 3.10) dan jalankan kembali di dalam `.venv`. |
| Error `ModuleNotFoundError` saat deploy di Streamlit Cloud | Versi Python di Streamlit Cloud bukan 3.11 atau file `requirements.txt` belum terunggah. | Pastikan `requirements.txt` ada di folder utama GitHub dan pilih Python **3.11** di *Advanced settings* Streamlit Cloud (lalu *Reboot app*). |
| Peta Jawa Tengah tampil kosong atau lambat | Koneksi internet sedang terputus atau terblokir (peta dasar diambil dari OpenStreetMap/Carto). | Periksa koneksi internet, atau ganti opsi *Gaya peta* antara `carto-positron` dan `open-street-map`. |
| Halaman *Demo Klasifikasi* terasa lambat saat pertama kali dibuka | Model Random Forest sedang dilatih satu kali pada seluruh data (`@st.cache_resource`). | Tunggu beberapa detik pada akses pertama; akses berikutnya akan langsung instan dari cache. |
| Muncul pesan *"Port 8501 is already in use"* saat menjalankan lokal | Masih ada jendela Streamlit lain yang berjalan. | Tutup jendela Command Prompt sebelumnya, atau jalankan `streamlit run app.py --server.port 8502`. |
