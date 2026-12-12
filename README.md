# House Prices MLOps — Prediksi Harga Rumah dari Notebook ke Produksi

**Assignment DSML43 Day 47 · Andi Yuswandi**

Model regresi harga rumah (Kaggle *House Prices*) yang dibungkus menjadi sistem MLOps kecil:
pipeline training modular dengan **validasi data** dan **quality gate**, **MLflow** (tracking + model registry +
alias `@champion`), **promote dan rollback** tanpa build ulang, **FastAPI** di Docker yang memuat model dari registry,
**structured logging (JSON)**, **Prometheus + Grafana**, dan **laporan drift** (PSI + KS/chi²).

---

## Daftar isi

1. [Tujuan, dataset, dan metrik](#1-tujuan-dataset-dan-metrik)
2. [Arsitektur dan port](#2-arsitektur-dan-port)
3. [Menjalankan dari nol](#3-menjalankan-dari-nol)
4. [Alur demo lengkap](#4-alur-demo-lengkap)
5. [Bukti hasil](#5-bukti-hasil)
6. [Keputusan desain](#6-keputusan-desain)
7. [Struktur repo](#7-struktur-repo)
8. [Kalau ini produksi sungguhan](#8-kalau-ini-produksi-sungguhan)
9. [Troubleshooting](#9-troubleshooting)

---

## 1. Tujuan, dataset, dan metrik

**Tujuan:** memprediksi harga jual rumah (`SalePrice`, USD) di Ames, Iowa dari 17 karakteristik rumah. Contoh
pemakaiannya: estimasi harga awal untuk penjual atau agen properti sebelum appraisal resmi.

**Dataset:** [Kaggle — House Prices: Advanced Regression Techniques](https://www.kaggle.com/competitions/house-prices-advanced-regression-techniques/data),
yang berasal dari *Ames Housing dataset* (Dean De Cock, 2011,
[Journal of Statistics Education](https://doi.org/10.1080/10691898.2011.11889627)).
`train.csv` berisi 1.460 rumah, 79 fitur, dan target `SalePrice`. `test.csv` berisi 1.459 rumah tanpa label dan
dipakai sebagai simulasi "data produksi".
**Lisensi:** data dipakai sesuai aturan kompetisi Kaggle untuk keperluan edukasi dan **tidak didistribusikan ulang**
di repo ini (`data/*.csv` ada di `.gitignore`). Unduh sendiri dari Kaggle (lihat §3). Dataset tidak berisi data
pribadi (nama, alamat, kontak).

**Fitur yang dipakai (17):**

| Numerik (12) | Kategori (5) |
|---|---|
| `OverallQual`, `OverallCond`, `GrLivArea`, `TotalBsmtSF`, `LotArea`, `GarageCars`, `FullBath`, `BedroomAbvGr`, `TotRmsAbvGrd`, `Fireplaces`, `YearBuilt`, `YearRemodAdd` | `Neighborhood`, `KitchenQual`, `ExterQual`, `CentralAir`, `BldgType` |

Alasan pemilihan: korelasinya kuat dengan harga (`OverallQual` 0.79, `GrLivArea` 0.71, `GarageCars` 0.64, …),
nilai kosongnya hampir nol, dan masuk akal diisi oleh pengguna API. Kolom seperti `LotFrontage` (259 nilai kosong)
atau kolom teknis yang jarang diketahui orang sengaja tidak dipakai.

**Model:** satu `sklearn` Pipeline: imputasi (median/modus) → one-hot → `GradientBoostingRegressor`, dibungkus
`TransformedTargetRegressor(log1p / expm1)`. Target dilatih dalam skala log karena harga rumah condong ke kanan,
sehingga error relatif rumah murah dan mahal lebih seimbang.

**Metrik** (di test set 20% yang sama untuk setiap run, `random_state=43`):

| Metrik | Kenapa |
|---|---|
| **MAE** (USD) | Metrik utama gate dan promote. Mudah dijelaskan: "rata-rata meleset $X". |
| **RMSE** (USD) | Lebih menghukum kesalahan besar (rumah mahal yang meleset jauh). |
| **R²** | Seberapa banyak variasi harga yang dijelaskan model. Gate kedua agar model tidak cuma "beruntung" di MAE. |
| MAPE | Pelengkap untuk penjelasan ke orang non-teknis ("meleset ±9%"). |

### Kenapa batas quality gate-nya `MAE ≤ $25.000` dan `R² ≥ 0,80`?

* **Baseline paling bodoh** (selalu tebak median harga training) memberi **MAE $54.218** di test set yang sama.
  Angka ini dicatat otomatis di setiap run sebagai `baseline_mae`.
* `$25.000` kurang lebih **setengah error baseline** dan **sekitar 14% dari rata-rata harga** ($180.921). Model yang
  lebih buruk dari itu tidak layak dipakai untuk estimasi harga.
* Model yang wajar (GBR default) mencapai **MAE ≈ $15.600, R² ≈ 0,905**, jadi ada ruang aman sekitar $9.000.
  Gate tidak akan menolak model bagus karena noise antar-run, tapi pasti menolak model rusak atau terlalu dangkal
  (contoh: 10 pohon depth 1 → MAE $43.252, R² 0,26 → **ditolak**).
* R² ≥ 0,80 menjaga agar model benar-benar menangkap pola, bukan sekadar mendekati median.

Batas bisa diubah tanpa menyentuh kode: `config.yaml` → `quality_gate`, atau env `MAX_MAE` / `MIN_R2`.

---

## 2. Arsitektur dan port

```mermaid
flowchart LR
    subgraph laptop["Laptop / container trainer"]
        T["python -m src.train<br/>validasi → preprocessing → train<br/>→ evaluasi → QUALITY GATE"]
        P["scripts/promote.py<br/>scripts/rollback.py"]
        D["scripts/drift_report.py"]
        TR["scripts/traffic.py<br/>scripts/smoke_test.py"]
    end
    subgraph compose["docker compose (jaringan internal)"]
        M[("MLflow :5000<br/>tracking + registry<br/>@champion / @challenger / @previous")]
        A["FastAPI :8000<br/>/predict /health /metrics<br/>/admin/reload"]
        PR["Prometheus :9090<br/>scrape /metrics tiap 5 dtk<br/>+ alert rules"]
        G["Grafana :3000<br/>dashboard ter-provision"]
    end
    T -- "params, metrics, tags,<br/>model (lolos gate saja)" --> M
    P -- "pindah alias" --> M
    P -- "POST /admin/reload<br/>(X-Admin-Token)" --> A
    A -- "load models:/house-prices@champion" --> M
    TR -- "POST /predict" --> A
    PR -- "pull /metrics" --> A
    G -- "PromQL" --> PR
    A -. "log JSON per request" .-> D
```

| Service | URL di laptop | Fungsi |
|---|---|---|
| FastAPI | http://localhost:8000/docs | API prediksi + dokumentasi Swagger |
| MLflow | http://localhost:5001 | Experiment tracking + Model Registry |
| Prometheus | http://localhost:9090 | Metrik + status alert (menu *Alerts*) |
| Grafana | http://localhost:3000 | Dashboard *House Prices – Model Monitoring* (bisa dilihat tanpa login) |

Semua port hanya dibuka di `127.0.0.1` dan bisa diganti lewat `.env`.

**Endpoint API**

| Method | Path | Keterangan |
|---|---|---|
| GET | `/health` | status, versi model yang melayani, run_id, uptime |
| POST | `/predict` | input 17 fitur (divalidasi Pydantic) → `predicted_price` (USD), `model_version`, `request_id`, `latency_ms` |
| GET | `/metrics` | metrik Prometheus (counter, histogram, gauge, metrik proses) |
| POST | `/admin/reload` | muat ulang `@champion`; **wajib header `X-Admin-Token`** kalau `ADMIN_TOKEN` diisi |

Error handling: semua error dijawab dengan format yang sama `{"error", "detail", "request_id"}`:
**422** untuk input tidak valid (tipe salah, di luar rentang, kategori asing, field hilang/berlebih,
`YearRemodAdd < YearBuilt`), **401** untuk token admin salah, **503** kalau model belum ada atau MLflow mati
(API tetap hidup), dan **500** untuk kesalahan tak terduga (dicatat lengkap di log, tidak bocor ke client).

---

## 3. Menjalankan dari nol

### Prasyarat

* **Docker Desktop** (Windows: backend WSL2), ruang disk kosong ±5 GB
* **Python 3.11** (opsional; semua perintah juga bisa dijalankan di container `trainer`)
* Akun Kaggle untuk mengunduh dataset

### Langkah (Windows PowerShell; macOS/Linux sama, ganti perintah salin)

```powershell
# 1. ambil kode
git clone <url-repo-ini> house-prices-mlops
cd house-prices-mlops

# 2. dataset: unduh "house-prices-advanced-regression-techniques.zip" dari Kaggle,
#    ekstrak train.csv dan test.csv ke folder data/
Expand-Archive house-prices-advanced-regression-techniques.zip -DestinationPath data

# 3. rahasia lokal (TIDAK di-commit): ganti ADMIN_TOKEN & GRAFANA_ADMIN_PASSWORD
Copy-Item .env.example .env
notepad .env

# 4. nyalakan 4 service (pertama kali: unduh image ±4 GB)
docker compose up -d --build
docker compose ps            # mlflow (healthy), api (healthy), prometheus, grafana -> Up
```

Saat pertama start, `/health` akan menjawab `"status": "degraded"` karena registry masih kosong. Ini memang
disengaja: API tetap hidup dan `/predict` menjawab 503 sampai ada model.

### Menjalankan script: di container (disarankan) atau di laptop

**Opsi A, lewat container `trainer`.** Tidak perlu Python di laptop, dan versi library pasti sama dengan API:

```powershell
docker compose run --rm trainer python -m src.train
```

**Opsi B, di laptop:**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
$env:ADMIN_TOKEN = "<isi sama dengan di .env>"   # untuk promote/rollback
python -m src.train
```

> **Catatan Windows:** di laptop dengan *Smart App Control / Windows Application Control* aktif, DLL pandas bisa
> diblokir (`ImportError: DLL load failed ... An Application Control policy has blocked this file`). Kalau begitu,
> jalankan script yang memakai pandas (`src.train`, `make_live_data.py`, `drift_report.py`) dengan Opsi A.
> `smoke_test.py` dan `traffic.py` sengaja tidak memakai pandas, jadi selalu bisa jalan di laptop.
> `promote.py` dan `rollback.py` tetap jalan di laptop yang terdampak itu.

Untuk mencatat commit Git di MLflow saat training lewat container:
`$env:GIT_SHA = git rev-parse --short HEAD` sebelum `docker compose run ...`.

---

## 4. Alur demo lengkap

Perintah di bawah memakai Opsi A (`docker compose run --rm trainer ...`, disingkat **`dcr`**). Di laptop, cukup
buang awalan itu.

```powershell
# 1. Training #1 -> lolos gate -> v1, otomatis @champion (karena belum ada champion)
dcr python -m src.train

# 2. Training sengaja dangkal -> DITOLAK gate (run FAILED, tidak masuk registry, exit code 1)
dcr python -m src.train --n-estimators 10 --max-depth 1 --run-name shallow-gbr10-depth1

# 3. Training kandidat lebih baik -> v2 @challenger
dcr python -m src.train --n-estimators 800 --learning-rate 0.03

# 4. API memuat @champion (v1) + smoke test
curl.exe -X POST -H "X-Admin-Token: <token>" http://localhost:8000/admin/reload
python scripts/smoke_test.py --expect-version 1

# 5. Promote: bandingkan MAE di test set yang sama -> v2 jadi @champion, v1 jadi @previous
python scripts/promote.py

# 6. Data "produksi" + trafik normal
dcr python scripts/make_live_data.py
python scripts/traffic.py --scenario live --n 300 --invalid 0.03

# 7. Rollback: @champion kembali ke @previous dalam hitungan detik (tanpa build ulang)
python scripts/rollback.py --reason "demo rollback"
curl.exe http://localhost:8000/health        # model_version kembali "1"
python scripts/promote.py                     # (kembalikan v2)

# 8. Trafik drift -> lihat Grafana & Prometheus Alerts
python scripts/traffic.py --scenario drift --n 450 --rate 5

# 9. Laporan drift (exit code 1 = ada fitur DRIFT -> pemicu retraining/alert)
dcr python scripts/drift_report.py --current data/live_normal.csv
dcr python scripts/drift_report.py --current data/live_drift.csv
docker compose logs api --no-log-prefix > logs/api.jsonl
dcr python scripts/drift_report.py --current logs/api.jsonl      # langsung dari log JSON API
```

---

## 5. Bukti hasil

Output terminal asli tiap langkah disimpan di [`docs/evidence/`](docs/evidence/). Screenshot UI disimpan di
[`docs/screenshots/`](docs/screenshots/).

### 5.1 Quality gate: lolos dan ditolak

```text
Run 'gbr400-lr0.05-depth3': MAE $15,578 | RMSE $22,290 | R2 0.905 | MAPE 9.0%  (baseline median: MAE $54,218)
[GATE LOLOS] MAE <= $25,000 dan R2 >= 0.8 -> terdaftar sebagai house-prices v1 (@challenger)
             Belum ada champion -> v1 langsung jadi @champion

Run 'shallow-gbr10-depth1': MAE $43,252 | RMSE $62,199 | R2 0.262 | MAPE 24.6%  (baseline median: MAE $54,218)
[GATE GAGAL] MAE $43,252 > batas $25,000; R2 0.262 < batas 0.80
             Model TIDAK didaftarkan. Run tetap tercatat di MLflow (status FAILED).
```

Daftar run di MLflow ([`10_mlflow_runs.txt`](docs/evidence/10_mlflow_runs.txt)):

```text
gbr400-lr0.05-depth3   FINISHED  gate=passed  mae= 15,578 r2=0.905 data_hash=1e18addf81e5
shallow-gbr10-depth1   FAILED    gate=failed  mae= 43,252 r2=0.262 data_hash=1e18addf81e5
gbr800-lr0.03-depth3   FINISHED  gate=passed  mae= 15,090 r2=0.908 data_hash=1e18addf81e5
aliases {'challenger': '2', 'champion': '2', 'previous': '1'}
```

![Daftar run MLflow](docs/screenshots/01_mlflow_runs.png)
![MLflow Model Registry](docs/screenshots/02_mlflow_registry.png)

### 5.2 Promote dan rollback

```text
Champion  v1: MAE $15,578  R2 0.905
Kandidat  v2: MAE $15,090  R2 0.908
[OK] @champion: v1 -> v2
[OK] API sekarang melayani v2

[OK] ROLLBACK @champion: v2 -> v1
  v1   MAE $15,578   R2 0.905  @champion
  v2   MAE $15,090   R2 0.908  @challenger @previous
[OK] API sekarang melayani v1
$ curl /health  (sesudah)
{"status":"ok","model_name":"house-prices","model_alias":"champion","model_version":"1", ...}
```

### 5.3 API di Docker + smoke test

```text
[OK] GET /health 200
[OK] model sudah dimuat (version=1, detail=None)
[OK] POST /predict valid -> 200 & harga masuk akal -> {"predicted_price":194544,"model_version":"1",...}
[OK] response membawa header X-Request-ID
[OK] POST /predict kategori tidak dikenal -> 422
[OK] POST /predict tahun tidak konsisten -> 422
[OK] POST /predict field hilang -> 422 + format error JSON
[OK] GET /metrics berisi predictions_total
SMOKE TEST LULUS
```

Rumah contoh (Id=1, harga asli $208.500) diprediksi $194.544.

### 5.4 Contoh log JSON (`docker compose logs api`)

```json
{"ts": "2026-12-12T00:01:06.810+00:00", "level": "INFO", "logger": "api", "event": "prediction", "request_id": "3450a77883bf", "model_version": "2", "features": {"OverallQual": 8, "GrLivArea": 1582, "YearBuilt": 2007, "Neighborhood": "NridgHt", "...": "..."}, "prediction": 256710, "latency_ms": 4.88}
{"ts": "2026-12-11T23:59:42.507+00:00", "level": "INFO", "logger": "api", "event": "model_reloaded", "old_version": "1", "new_version": "2"}
{"ts": "2026-12-12T00:01:06.375+00:00", "level": "INFO", "logger": "api", "event": "system_metrics", "uptime_s": 270, "rss_mb": 337.0, "cpu_seconds": 14.45, "requests_total": 939, "predictions_total": 893, "model_version": "2"}
```

Event yang dicatat:

| Tahap | Event |
|---|---|
| Preprocessing data | `data_loaded`, `data_validated` / `data_validation_failed`, `preprocess_outliers_removed`, `preprocess_split` |
| Training | `pipeline_started`, `training_started`, `training_finished` (durasi), `evaluation`, `quality_gate_passed` / `quality_gate_failed`, `model_registered`, `model_promoted` |
| Request prediksi | `prediction` (request_id, versi, fitur, prediksi, latency), `validation_error`, `request_failed`, `prediction_failed` |
| Sistem | `api_started`, `system_metrics` (tiap 30 dtk: memori, CPU, jumlah request), `model_loaded`, `model_reloaded`, `model_load_failed` |

Log training ditulis ke terminal (format `key=value`) **dan** ke `logs/train.jsonl` (JSON). Log API ke stdout (JSON).

### 5.5 Dashboard Grafana

Dashboard ter-provision dari file [`monitoring/grafana/dashboards/house-prices.json`](monitoring/grafana/dashboards/house-prices.json),
berisi 12 panel: versi model yang melayani, total prediksi, error rate 5xx, p95 latency, request rate per status,
latency p50/p95, harga prediksi (rata-rata/median), drift watch YearBuilt, **distribusi fitur GrLivArea**,
drift watch GrLivArea/OverallQual, prediksi per versi model (efek promote/rollback), serta memori dan CPU proses API.

![Dashboard Grafana (atas)](docs/screenshots/03_grafana_dashboard.png)
![Dashboard Grafana (bawah)](docs/screenshots/03b_grafana_dashboard_bawah.png)

**Alert Prometheus** ([`alerts.yml`](monitoring/prometheus/alerts.yml)): `ApiDown`, `ModelTidakDimuat`,
`ErrorRateTinggi` (>5% 5xx), `LatencyP95Lambat` (>500 ms), `DriftTahunBangun` (rata-rata YearBuilt > 1990),
dan `DriftLuasBangunan` (rata-rata GrLivArea > 1650). Saat trafik drift dikirim, kedua alert drift **firing**:

![Alert Prometheus](docs/screenshots/04_prometheus_alerts.png)

### 5.6 Laporan drift

**Cara membuat data drift:** filter segmen yang realistis, yaitu hanya rumah di `test.csv` (tidak dipakai training)
yang dibangun **tahun 2000 ke atas**. Skenarionya: API mulai dipakai developer perumahan baru, sehingga input yang
datang didominasi rumah baru, lebih besar, kualitas lebih tinggi, dan di lingkungan tertentu. Data normal adalah
sampel acak 400 rumah dari `test.csv`.

**Data normal** → `0 fitur DRIFT, 0 WASPADA`, exit code **0**:

```text
fitur          rata-rata ref -> sekarang          p-value     PSI  status
OverallQual    6.1 -> 6.0 (-2%)                      0.63   0.010  AMAN
GrLivArea      1515.5 -> 1455.7 (-4%)                 0.1   0.029  AMAN
YearBuilt      1971.3 -> 1967.4 (-0%)               0.056   0.031  AMAN
Neighborhood   (modus NAmes -> NAmes)                0.22   0.096  AMAN
... (17 fitur, semuanya AMAN)
Ringkasan: 0 fitur DRIFT, 0 WASPADA  ->  exit code 0
```

**Data drift** → `11 fitur DRIFT, 5 WASPADA`, exit code **1**:

```text
fitur          rata-rata ref -> sekarang          p-value     PSI  status
OverallQual    6.1 -> 7.5 (+23%)                  2.5e-61   1.733  DRIFT
GrLivArea      1515.5 -> 1722.3 (+14%)            4.1e-17   0.698  DRIFT
GarageCars     1.8 -> 2.3 (+32%)                  5.3e-22   1.271  DRIFT
YearBuilt      1971.3 -> 2004.8 (+2%)            1.4e-165   5.721  DRIFT
Neighborhood   (modus NAmes -> NridgHt)           1.1e-77   2.688  DRIFT
KitchenQual    (modus TA -> Gd)                   1.2e-67   1.624  DRIFT
BedroomAbvGr   2.9 -> 2.8 (-4%)                      0.37   0.027  AMAN
... (lengkap: docs/evidence/08_drift_drift.txt)
Ringkasan: 11 fitur DRIFT, 5 WASPADA  ->  exit code 1
```

**Interpretasi:**
* Data normal stabil: semua PSI < 0,10 dan p-value > 0,01. Model aman dipakai.
* Pada data drift, pergeseran terbesar ada di fitur waktu (`YearBuilt` PSI 5,7, `YearRemodAdd` 4,7), lalu
  `Neighborhood` (modus pindah dari NAmes ke NridgHt) dan fitur kualitas (`OverallQual`, `KitchenQual`, `ExterQual`).
  Ini konsisten dengan segmen "rumah baru". `BedroomAbvGr` tetap AMAN karena rumah baru tidak otomatis punya lebih
  banyak kamar.
* Akibatnya bagi model: hanya 27% rumah di data training (388 dari 1.460) dibangun tahun 2000 ke atas. Prediksi untuk segmen ini paling
  berisiko meleset, terutama untuk kombinasi kualitas tinggi dan luas besar yang jarang di training.
* Tindakan yang disarankan: kumpulkan label (harga jual asli) untuk segmen baru, cek MAE live (otomatis dihitung
  `drift_report.py` kalau data membawa kolom `SalePrice`), lalu latih ulang. Model baru hanya dipromosikan kalau
  lolos gate dan MAE-nya lebih baik di test set yang sama.

Ambang status: **DRIFT** kalau PSI ≥ 0,25, **WASPADA** kalau PSI ≥ 0,10 atau p < 0,01. Ambang p-value dibuat lebih
ketat dari 0,05 karena ada 17 fitur yang diuji sekaligus, sehingga 0,05 terlalu sering memberi alarm palsu.

---

## 6. Keputusan desain

| Keputusan | Alasan |
|---|---|
| Preprocessing kolom (imputasi, one-hot) **di dalam Pipeline** | Ikut tersimpan bersama model. API cukup mengirim fitur mentah, sehingga tidak ada *training-serving skew*. |
| Outlier dibuang **hanya di data training**, dicatat Id-nya | 2 rumah (Id 524, 1299) sangat besar tapi dijual murah (penjualan tidak wajar). Pembuat dataset sendiri menyarankan membuangnya. |
| Validasi data 6 cek | Kolom wajib, jumlah baris minimum, SalePrice positif dan tidak kosong, Id unik, proporsi nilai kosong per fitur ≤ 5%, rentang fisik (luas > 0, kualitas 1–10, renovasi ≥ tahun bangun), serta kategori yang dikenal. |
| Target `log1p` | Distribusi harga condong ke kanan. Skala log menyeimbangkan error rumah murah dan mahal. |
| Quality gate pakai `raise` | Run gagal → status **FAILED** di MLflow, model tidak pernah menyentuh registry. |
| Promote membandingkan MAE di test set yang sama | Split pakai seed tetap, dan `data_hash` dicatat sebagai tag sehingga perbandingan antar versi adil. |
| Alias `@champion` / `@challenger` / `@previous` | API memuat versi lewat alias. Rollback cukup memindahkan alias, tanpa build ulang image. |
| Model disimpan dalam format **skops** (bukan pickle) | Lebih aman dimuat. Tipe yang dipercaya dihitung dari objek yang kita buat sendiri. |
| `/admin/reload` dilindungi `ADMIN_TOKEN` (perbandingan constant-time) | Mencegah orang luar mengganti model yang melayani. |
| `extra="forbid"` di schema | Typo nama field langsung ditolak 422, tidak diam-diam diabaikan. |
| Log tanpa data pribadi | Fitur rumah bukan data pribadi. Nilai input yang ditolak tidak dicatat, hanya nama field dan pesannya. |

---

## 7. Struktur repo

```
README.md               <- dokumen ini
requirements.txt        <- versi dikunci (==), satu file untuk training & serving
config.yaml             <- angka keputusan: path, hyperparameter, batas gate, alamat MLflow
.env.example            <- contoh port/password/token (.env TIDAK di-commit)
Dockerfile              <- multi-stage, python:3.11-slim, user non-root, healthcheck
docker-compose.yml      <- mlflow + api + prometheus + grafana (+ trainer, profile "tools")
src/
  config.py             <- baca config + override env; daftar fitur & kategori
  logging_utils.py      <- structured logging (JSON / key=value) untuk pipeline & API
  data.py               <- load, validasi (6 cek), buang outlier, split
  evaluate.py           <- MAE/RMSE/R²/MAPE, baseline median, quality gate
  registry.py           <- helper MLflow registry + reload API
  train.py              <- pipeline lengkap (python -m src.train)
app/
  schemas.py            <- kontrak request/response/error (Pydantic)
  model_loader.py       <- muat models:/house-prices@champion, hot reload
  metrics.py            <- counter, histogram, gauge Prometheus
  main.py               <- /health /predict /metrics /admin/reload + error handler
scripts/
  promote.py  rollback.py  smoke_test.py  traffic.py  make_live_data.py  drift_report.py
monitoring/
  prometheus/prometheus.yml, alerts.yml
  grafana/provisioning/(datasources, dashboards), grafana/dashboards/house-prices.json
docs/evidence/          <- output terminal asli setiap langkah demo
docs/screenshots/       <- screenshot MLflow, Grafana, Prometheus
data/                   <- train.csv & test.csv dari Kaggle (tidak di-commit)
```

**Pemetaan ke brief LMS:**

| Brief | Implementasi |
|---|---|
| Produksi modular code | `src/`, `app/`, `scripts/`, semua angka di `config.yaml`/env |
| MLflow: parameter, RMSE/MAE/R², artifact model | `src/train.py`: `log_params`, `log_metrics`, `log_model` + registry |
| Structured logging: preprocessing, training, request prediksi, metrik sistem | `src/logging_utils.py` + event di §5.4 |
| FastAPI + validasi request/response + error handling | `app/schemas.py`, `app/main.py` (422/401/503/500, format error seragam) |
| Dockerfile + docker-compose (FastAPI + monitoring) | `Dockerfile`, `docker-compose.yml` (mlflow, api, prometheus, grafana) |

---

## 8. Kalau ini produksi sungguhan

Endpoint admin akan saya pindah ke jaringan internal di balik autentikasi sungguhan (OAuth/mTLS), bukan sekadar
token statis, dan semua rahasia disimpan di secret manager. Backend MLflow memakai PostgreSQL dan artifact di
object storage (S3/GCS) dengan backup, bukan SQLite di volume lokal. Alert Prometheus diteruskan lewat
**Alertmanager** ke Slack/PagerDuty dengan aturan `for:` yang lebih panjang supaya tidak berisik. Retraining
dijadwalkan (cron/Prefect/Airflow) memanggil `python -m src.train` yang sama dan dipicu juga oleh exit code 1 dari
`drift_report.py`. Promote ke produksi lewat canary atau shadow deployment, tidak langsung 100%. Data diberi versi
(DVC/lakeFS) dan label harga jual asli dikumpulkan kembali untuk memantau MAE live. API dijalankan dengan beberapa
replika di belakang load balancer, plus rate limiting, dan pipeline CI menjalankan unit test, smoke test, serta
build image setiap commit.

---

## 9. Troubleshooting

| Gejala | Penyebab & solusi |
|---|---|
| `ImportError: DLL load failed ... Application Control policy` | Windows memblokir DLL pandas. Jalankan via `docker compose run --rm trainer ...` (§3 Opsi A). |
| `/health` → `degraded`, `/predict` → 503 | Registry belum punya `@champion`. Latih model, lalu `POST /admin/reload` (dengan token). |
| `promote.py` → `[GAGAL] API menolak reload (401)` | Set `$env:ADMIN_TOKEN` sama dengan nilai di `.env`. |
| Grafana "No data" | Kirim trafik dulu: `python scripts/traffic.py`. Panel memakai `rate(...[1m])`. |
| MLflow `Invalid Host header` | Sudah ditangani `--allowed-hosts` di compose. Pastikan memakai image `mlflow:v3.18.0`. |
| Port bentrok | Ganti `API_PORT` / `MLFLOW_PORT` / dst. di `.env`, lalu `docker compose up -d`. |
| Reset total (hapus semua run & model) | `docker compose down -v` (menghapus volume mlflow/prometheus/grafana). |
