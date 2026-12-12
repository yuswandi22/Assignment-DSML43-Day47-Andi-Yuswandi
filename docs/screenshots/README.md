# Screenshot bukti

Simpan screenshot dengan nama berikut (dirujuk dari README utama):

| File | Isi | Buka di |
|---|---|---|
| `01_mlflow_runs.png` | Daftar run experiment `house-prices-ames`: 2 FINISHED + 1 FAILED (kolom mae, r2) | http://localhost:5001 → Experiments |
| `02_mlflow_registry.png` | Model `house-prices`: v1 & v2 dengan alias `@champion` / `@challenger` / `@previous` | http://localhost:5001 → Models |
| `03_grafana_dashboard.png` | Dashboard bagian ATAS (versi model, total prediksi, error rate, p95, request rate, latency, harga, drift YearBuilt) | http://localhost:3000 |
| `03b_grafana_dashboard_bawah.png` | Dashboard bagian BAWAH (distribusi GrLivArea, drift GrLivArea, prediksi per versi, memori/CPU) | http://localhost:3000 |
| `04_prometheus_alerts.png` | Menu Alerts: `DriftTahunBangun` & `DriftLuasBangunan` firing | http://localhost:9090/alerts |
| (opsional) `05_swagger.png` | Halaman Swagger `/docs` dengan contoh request `/predict` | http://localhost:8000/docs |
