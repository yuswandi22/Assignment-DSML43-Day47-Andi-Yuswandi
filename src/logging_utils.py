"""src/logging_utils.py — structured logging yang dipakai bersama oleh pipeline training DAN API.

Setiap kejadian = satu event bernama + field terstruktur:
    log.info("data_validated", extra={"fields": {"rows": 1460, "columns": 81}})

Dua format output:
  * JSON (satu baris per event)   -> dibaca mesin: file logs/*.jsonl, `docker compose logs api`
  * teks key=value (opsional)     -> enak dibaca manusia di terminal saat training
"""
from __future__ import annotations

import json
import logging
import os
import sys
from datetime import datetime, timezone
from pathlib import Path


class JsonFormatter(logging.Formatter):
    """SATU baris JSON per kejadian (bisa di-grep, di-parse, dikirim ke log aggregator)."""

    def format(self, record: logging.LogRecord) -> str:
        entry = {
            "ts": datetime.fromtimestamp(record.created, tz=timezone.utc).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "event": record.getMessage(),
        }
        entry.update(getattr(record, "fields", {}))  # isi dari extra={"fields": {...}}
        if record.exc_info:
            entry["error"] = self.formatException(record.exc_info)
        return json.dumps(entry, ensure_ascii=False, default=str)


class KeyValueFormatter(logging.Formatter):
    """`06:20:01 INFO  training_finished duration_s=3.2 n_estimators=400` — terstruktur tapi ramah mata."""

    def format(self, record: logging.LogRecord) -> str:
        ts = datetime.fromtimestamp(record.created).strftime("%H:%M:%S")
        fields = " ".join(f"{k}={v}" for k, v in getattr(record, "fields", {}).items())
        line = f"{ts} {record.levelname:<7} {record.getMessage()} {fields}".rstrip()
        if record.exc_info:
            line += "\n" + self.formatException(record.exc_info)
        return line


def setup_logging(level: str | None = None, console: str | None = None,
                  log_file: str | Path | None = None) -> None:
    """Pasang handler di root logger.

    console : "json" (default) atau "text"  — env LOG_FORMAT
    log_file: path file .jsonl tambahan (selalu JSON) — env LOG_FILE
    """
    console = (console or os.getenv("LOG_FORMAT", "json")).lower()
    log_file = log_file or os.getenv("LOG_FILE")

    stream = logging.StreamHandler(sys.stdout)
    stream.setFormatter(KeyValueFormatter() if console == "text" else JsonFormatter())
    handlers: list[logging.Handler] = [stream]
    if log_file:
        try:
            Path(log_file).parent.mkdir(parents=True, exist_ok=True)
            fh = logging.FileHandler(log_file, encoding="utf-8")
            fh.setFormatter(JsonFormatter())
            handlers.append(fh)
        except OSError as err:  # folder read-only (mis. di container) -> tetap jalan, log ke stdout saja
            print(f"[log] tidak bisa menulis {log_file}: {err}", file=sys.stderr)

    root = logging.getLogger()
    root.handlers[:] = handlers
    root.setLevel(level or os.getenv("LOG_LEVEL", "INFO"))
    # library pihak ketiga ikut format yang sama, tapi jangan terlalu cerewet
    for name in ("uvicorn", "uvicorn.error", "mlflow"):
        lg = logging.getLogger(name)
        lg.handlers[:] = []
        lg.propagate = True
    for noisy in ("urllib3", "alembic", "git", "httpx"):
        logging.getLogger(noisy).setLevel(logging.WARNING)
    # access log bawaan uvicorn dimatikan: request sudah dicatat sendiri (1 baris JSON per /predict)
    access = logging.getLogger("uvicorn.access")
    access.handlers[:] = []
    access.propagate = False
    logging.captureWarnings(True)  # warnings Python -> masuk log juga


def get_logger(name: str) -> logging.Logger:
    return logging.getLogger(name)
