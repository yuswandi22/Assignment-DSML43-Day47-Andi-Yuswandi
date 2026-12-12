"""app/main.py — API prediksi harga rumah (Ames, Iowa) yang siap produksi.

  1. Model diambil dari MLflow Registry (models:/house-prices@champion), bukan file .pkl di image.
  2. Validasi request/response dengan Pydantic; SEMUA error dijawab dengan format JSON yang sama.
  3. Setiap request /predict menghasilkan SATU baris log JSON (request_id, versi, fitur, prediksi, latency).
  4. /metrics untuk Prometheus; log "system_metrics" berkala (memori, CPU, jumlah request).
  5. /admin/reload (dilindungi token) untuk ganti model tanpa build ulang image.
"""
from __future__ import annotations

import asyncio
import hmac
import os
import time
import uuid
from contextlib import asynccontextmanager, suppress

import pandas as pd
from fastapi import FastAPI, Header, HTTPException, Request, Response
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from prometheus_client import CONTENT_TYPE_LATEST, REGISTRY, generate_latest

from app.metrics import (
    FEATURE_GRLIVAREA, FEATURE_OVERALLQUAL, FEATURE_YEARBUILT, LATENCY, MODEL_INFO, MODEL_LOADED_AT,
    PREDICTED_PRICE, PREDICTIONS, REQUESTS,
)
from app.model_loader import MODEL_ALIAS, MODEL_NAME, ModelStore
from app.schemas import ErrorResponse, HouseFeatures, PredictionResponse
from src.logging_utils import get_logger, setup_logging

setup_logging()
log = get_logger("api")
store = ModelStore()
STARTED_AT = time.time()
ADMIN_TOKEN = os.getenv("ADMIN_TOKEN", "")
SYSTEM_METRICS_INTERVAL_S = float(os.getenv("SYSTEM_METRICS_INTERVAL_S", "60"))


def _update_model_info() -> None:
    MODEL_INFO.clear()
    if store.current:
        MODEL_INFO.labels(version=store.current.version).set(1)
        MODEL_LOADED_AT.set(store.current.loaded_at)


def _sample(name: str, labels: dict | None = None) -> float:
    return REGISTRY.get_sample_value(name, labels or {}) or 0.0


def system_snapshot() -> dict:
    """Metrik performa sistem saat ini (dibaca dari registry Prometheus yang sama)."""
    total = sum(m.value for metric in REQUESTS.collect() for m in metric.samples
                if m.name.endswith("_total"))
    preds = sum(m.value for metric in PREDICTIONS.collect() for m in metric.samples
                if m.name.endswith("_total"))
    return {
        "uptime_s": round(time.time() - STARTED_AT),
        "rss_mb": round(_sample("process_resident_memory_bytes") / 1e6, 1),  # 0 di non-Linux
        "cpu_seconds": round(_sample("process_cpu_seconds_total"), 2),
        "requests_total": int(total),
        "predictions_total": int(preds),
        "model_version": store.current.version if store.current else None,
    }


async def _log_system_metrics() -> None:
    while True:
        await asyncio.sleep(SYSTEM_METRICS_INTERVAL_S)
        log.info("system_metrics", extra={"fields": system_snapshot()})


@asynccontextmanager
async def lifespan(app: FastAPI):
    if not ADMIN_TOKEN:
        log.warning("admin_token_not_set", extra={"fields": {
            "detail": "ADMIN_TOKEN kosong: /admin/reload TIDAK dilindungi (hanya untuk dev lokal)"}})
    store.try_load()  # registry masih kosong? API tetap hidup, /predict menjawab 503
    _update_model_info()
    task = asyncio.create_task(_log_system_metrics())
    log.info("api_started", extra={"fields": system_snapshot()})
    yield
    task.cancel()
    with suppress(asyncio.CancelledError):
        await task
    log.info("api_stopped", extra={"fields": system_snapshot()})


app = FastAPI(
    title="House Prices API",
    description="Prediksi harga rumah di Ames, Iowa (USD). Model dari MLflow Registry + monitoring Prometheus.",
    version="1.0.0",
    lifespan=lifespan,
    responses={422: {"model": ErrorResponse}, 503: {"model": ErrorResponse}, 500: {"model": ErrorResponse}},
)


# ---------- middleware: request id + metrik untuk SEMUA endpoint ----------
@app.middleware("http")
async def observe_requests(request: Request, call_next):
    request.state.request_id = request.headers.get("x-request-id") or uuid.uuid4().hex[:12]
    start = time.perf_counter()
    response = await call_next(request)
    route = request.scope.get("route")
    endpoint = route.path if route else "unmatched"  # template route -> label tidak meledak
    if endpoint != "/metrics":
        REQUESTS.labels(endpoint=endpoint, status=str(response.status_code)).inc()
        LATENCY.labels(endpoint=endpoint).observe(time.perf_counter() - start)
        if response.status_code >= 400:
            log.warning("request_failed", extra={"fields": {
                "request_id": request.state.request_id, "endpoint": endpoint,
                "method": request.method, "status": response.status_code}})
    response.headers["X-Request-ID"] = request.state.request_id
    return response


# ---------- error handling: satu format JSON untuk semua error ----------
def _error(status: int, error: str, request: Request, detail=None) -> JSONResponse:
    body = ErrorResponse(error=error, detail=detail, request_id=getattr(request.state, "request_id", None))
    return JSONResponse(status_code=status, content=body.model_dump())


@app.exception_handler(RequestValidationError)
async def on_validation_error(request: Request, exc: RequestValidationError):
    # hanya lokasi + pesan (tanpa nilai input) -> aman dicatat & dikembalikan
    errors = [{"field": ".".join(str(p) for p in e["loc"] if p != "body"), "message": e["msg"]}
              for e in exc.errors()]
    log.info("validation_error", extra={"fields": {
        "request_id": getattr(request.state, "request_id", None), "errors": errors}})
    return _error(422, "Input tidak valid", request, errors)


@app.exception_handler(HTTPException)
async def on_http_error(request: Request, exc: HTTPException):
    return _error(exc.status_code, str(exc.detail), request)


@app.exception_handler(Exception)
async def on_unexpected_error(request: Request, exc: Exception):
    log.exception("unhandled_error", extra={"fields": {
        "request_id": getattr(request.state, "request_id", None), "path": request.url.path}})
    return _error(500, "Terjadi kesalahan internal", request)


# ---------- endpoint ----------
@app.get("/")
def root():
    return {"message": "House Prices API (Ames, Iowa)", "docs": "/docs", "health": "/health"}


@app.get("/health")
def health():
    cur = store.current
    return {
        "status": "ok" if cur else "degraded",
        "model_name": MODEL_NAME,
        "model_alias": MODEL_ALIAS,
        "model_version": cur.version if cur else None,
        "run_id": cur.run_id if cur else None,
        "uptime_s": round(time.time() - STARTED_AT),
        "detail": None if cur else store.last_error,
    }


@app.post("/predict", response_model=PredictionResponse)
def predict(features: HouseFeatures, request: Request):
    current = store.current
    request_id = request.state.request_id
    if current is None:
        raise HTTPException(503, "Model belum tersedia: latih & daftarkan model, lalu POST /admin/reload")
    start = time.perf_counter()
    try:
        X = pd.DataFrame([features.model_dump()])
        price = float(current.model.predict(X)[0])
    except Exception:
        log.exception("prediction_failed", extra={"fields": {
            "request_id": request_id, "model_version": current.version}})
        raise HTTPException(500, "Prediksi gagal") from None
    latency_ms = round((time.perf_counter() - start) * 1000, 2)

    # Satu baris log JSON per request: cukup untuk audit & bahan laporan drift (tanpa data pribadi)
    log.info("prediction", extra={"fields": {
        "request_id": request_id,
        "model_version": current.version,
        "features": features.model_dump(),
        "prediction": round(price),
        "latency_ms": latency_ms,
    }})
    # Metrik untuk Prometheus -> Grafana
    PREDICTIONS.labels(model_version=current.version).inc()
    PREDICTED_PRICE.observe(price)
    FEATURE_GRLIVAREA.observe(features.GrLivArea)
    FEATURE_OVERALLQUAL.observe(features.OverallQual)
    FEATURE_YEARBUILT.observe(features.YearBuilt)

    return PredictionResponse(predicted_price=round(price), model_version=current.version,
                              request_id=request_id, latency_ms=latency_ms)


@app.post("/admin/reload")
def reload_model(x_admin_token: str | None = Header(default=None)):
    """Muat ulang @champion dari registry (dipanggil setelah promote / rollback).
    Dilindungi header X-Admin-Token kalau env ADMIN_TOKEN diisi."""
    if ADMIN_TOKEN and not hmac.compare_digest(x_admin_token or "", ADMIN_TOKEN):
        raise HTTPException(401, "Token admin salah atau tidak ada (header X-Admin-Token)")
    try:
        old, new = store.reload()
    except Exception as err:  # noqa: BLE001
        log.error("model_reload_failed", extra={"fields": {"error": str(err)[:300]}})
        raise HTTPException(503, f"Gagal memuat @{MODEL_ALIAS}: {err.__class__.__name__}") from None
    _update_model_info()
    log.info("model_reloaded", extra={"fields": {"old_version": old, "new_version": new}})
    return {"old_version": old, "new_version": new}


@app.get("/metrics")
def metrics():
    return Response(generate_latest(), media_type=CONTENT_TYPE_LATEST)
