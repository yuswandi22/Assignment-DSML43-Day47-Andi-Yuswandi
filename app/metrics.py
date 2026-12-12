"""app/metrics.py — metrik Prometheus. /metrics cuma teks; Prometheus yang datang membacanya (pull).

Metrik sistem proses (CPU, memori, file descriptor) otomatis disediakan prometheus_client di Linux:
process_cpu_seconds_total, process_resident_memory_bytes, ... -> ikut tampil di Grafana.
"""
from prometheus_client import Counter, Gauge, Histogram

# COUNTER: hanya naik. Dipakai sebagai laju (request/detik) dan error rate.
REQUESTS = Counter(
    "api_requests_total", "Jumlah request HTTP", ["endpoint", "status"]
)
PREDICTIONS = Counter(
    "predictions_total", "Jumlah prediksi sukses", ["model_version"]
)

# HISTOGRAM: sebaran nilai -> persentil (p50, p95), bukan cuma rata-rata.
LATENCY = Histogram(
    "api_request_latency_seconds",
    "Latency request HTTP (detik)",
    ["endpoint"],
    buckets=(0.005, 0.01, 0.025, 0.05, 0.075, 0.1, 0.25, 0.5, 1.0, 2.5),
)
PREDICTED_PRICE = Histogram(
    "predicted_price_usd",
    "Sebaran harga hasil prediksi (USD)",
    buckets=(75e3, 100e3, 130e3, 160e3, 200e3, 250e3, 300e3, 400e3, 550e3, 750e3),
)
# Fitur yang dipantau untuk drift (rata-rata training: GrLivArea ~1515 sq ft, OverallQual ~6.1,
# YearBuilt ~1971). Histogram -> bisa dihitung rata-rata (sum/count) dan sebarannya.
FEATURE_GRLIVAREA = Histogram(
    "input_grlivarea_sqft",
    "Sebaran fitur GrLivArea di request (untuk memantau drift)",
    buckets=(800, 1000, 1200, 1400, 1600, 1800, 2000, 2400, 3000, 4000),
)
FEATURE_OVERALLQUAL = Histogram(
    "input_overallqual",
    "Sebaran fitur OverallQual di request (untuk memantau drift)",
    buckets=(3, 4, 5, 6, 7, 8, 9, 10),
)
FEATURE_YEARBUILT = Histogram(
    "input_yearbuilt",
    "Sebaran fitur YearBuilt di request (untuk memantau drift)",
    buckets=(1920, 1940, 1960, 1970, 1980, 1990, 2000, 2005, 2010),
)

# GAUGE: nilai saat ini, bisa naik-turun.
MODEL_INFO = Gauge(
    "model_version_info", "Versi model yang sedang melayani (nilai selalu 1)", ["version"]
)
MODEL_LOADED_AT = Gauge(
    "model_loaded_timestamp_seconds", "Waktu (unix) model terakhir dimuat"
)

# Buat seri /predict sejak awal (nilai 0) supaya grafik error rate menunjukkan 0, bukan "No data".
for _status in ("200", "422", "500", "503"):
    REQUESTS.labels(endpoint="/predict", status=_status)
