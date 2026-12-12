"""src/data.py — ambil data, VALIDASI, preprocessing tingkat baris, lalu split.

Checkpoint pertama pipeline: data rusak dihentikan di sini, bukan setelah model jadi.
Setiap tahap mencatat event log terstruktur (berapa baris masuk/keluar, kenapa berhenti).
Preprocessing tingkat kolom (imputasi, one-hot) TIDAK di sini, tapi di dalam Pipeline sklearn
(src/train.py) supaya ikut tersimpan bersama model -> tidak ada training-serving skew.
"""
from __future__ import annotations

import hashlib
import logging
from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import CATEGORICAL_FEATURES, CATEGORIES, FEATURES, TARGET, Config

log = logging.getLogger("pipeline.data")


class DataValidationError(ValueError):
    """Data tidak layak dipakai untuk training."""


def load_data(path: str | Path) -> pd.DataFrame:
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"{path} tidak ada. Unduh train.csv dari Kaggle 'House Prices - Advanced Regression "
            "Techniques' lalu taruh di folder data/ (lihat README)."
        )
    # "NA" di dataset ini kadang berarti "tidak punya" (mis. tanpa garasi), bukan hilang.
    # Untuk fitur yang kita pakai, NA memang berarti data hilang -> biarkan jadi NaN.
    df = pd.read_csv(path)
    log.info("data_loaded", extra={"fields": {"path": str(path), "rows": len(df), "columns": df.shape[1]}})
    return df


def validate(df: pd.DataFrame, min_rows: int = 1000, max_null_fraction: float = 0.05) -> pd.DataFrame:
    """Cek skema & isi data. Kalau ada masalah -> DataValidationError (pipeline berhenti)."""
    missing = [c for c in FEATURES + [TARGET] if c not in df.columns]
    if missing:
        raise DataValidationError(f"Kolom wajib tidak ada: {missing}")

    problems = []
    # 1. cukup banyak baris untuk dilatih + diuji
    if len(df) < min_rows:
        problems.append(f"baris cuma {len(df)} (< {min_rows})")
    # 2. target wajib ada & positif (harga jual)
    if df[TARGET].isna().any():
        problems.append(f"{int(df[TARGET].isna().sum())} baris tanpa SalePrice")
    if (df[TARGET] <= 0).any():
        problems.append("ada SalePrice <= 0")
    # 3. ID unik -> tidak ada rumah yang tercatat dua kali
    if "Id" in df.columns and df["Id"].duplicated().any():
        problems.append(f"Id duplikat: {int(df['Id'].duplicated().sum())}")
    # 4. nilai kosong per fitur masih bisa diimputasi kalau sedikit
    null_frac = df[FEATURES].isna().mean()
    too_many = null_frac[null_frac > max_null_fraction]
    if not too_many.empty:
        problems.append(f"nilai kosong > {max_null_fraction:.0%}: {too_many.round(3).to_dict()}")
    # 5. rentang nilai yang masuk akal secara fisik
    if (df["GrLivArea"] <= 0).any():
        problems.append("ada GrLivArea <= 0")
    if (df["LotArea"] <= 0).any():
        problems.append("ada LotArea <= 0")
    for col in ("OverallQual", "OverallCond"):
        if not df[col].dropna().between(1, 10).all():
            problems.append(f"{col} di luar 1-10")
    if (df["YearRemodAdd"] < df["YearBuilt"]).any():
        problems.append("ada YearRemodAdd < YearBuilt")
    # 6. kategori yang tidak dikenal = data dari sumber/format lain
    for col in CATEGORICAL_FEATURES:
        unknown = sorted(set(df[col].dropna()) - set(CATEGORIES[col]))
        if unknown:
            problems.append(f"{col} tidak dikenal: {unknown}")

    if problems:
        log.error("data_validation_failed", extra={"fields": {"problems": problems}})
        raise DataValidationError("; ".join(problems))
    log.info("data_validated", extra={"fields": {
        "rows": len(df), "checks": 6,
        "null_cells": int(df[FEATURES].isna().sum().sum()),
    }})
    return df


def remove_outliers(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Buang penjualan tidak wajar: rumah sangat besar tapi harganya murah (disarankan pembuat dataset)."""
    mask = (df["GrLivArea"] > cfg.outlier_min_grlivarea) & (df[TARGET] < cfg.outlier_max_price)
    out = df.loc[~mask].reset_index(drop=True)
    log.info("preprocess_outliers_removed", extra={"fields": {
        "rule": f"GrLivArea > {cfg.outlier_min_grlivarea:g} & SalePrice < {cfg.outlier_max_price:g}",
        "removed_ids": df.loc[mask, "Id"].tolist() if "Id" in df.columns else int(mask.sum()),
        "rows_before": len(df), "rows_after": len(out),
    }})
    return out


def split(df: pd.DataFrame, test_size: float, random_state: int):
    """Train/test split dengan seed tetap -> test set SAMA untuk setiap run (adil dibandingkan)."""
    X_train, X_test, y_train, y_test = train_test_split(
        df[FEATURES], df[TARGET], test_size=test_size, random_state=random_state
    )
    log.info("preprocess_split", extra={"fields": {
        "train_rows": len(X_train), "test_rows": len(X_test),
        "test_size": test_size, "random_state": random_state,
        "n_features": len(FEATURES),
    }})
    return X_train, X_test, y_train, y_test


def file_hash(path: str | Path) -> str:
    """Sidik jari file data (12 karakter pertama SHA-256) -> 'dilatih pakai data yang mana?'"""
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()[:12]
