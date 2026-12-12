"""src/evaluate.py — ukur model + QUALITY GATE (gerbang mutu sebelum registry)."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error


class QualityGateError(Exception):
    """Model tidak lolos gerbang mutu -> tidak boleh didaftarkan ke registry."""


def evaluate(model, X, y) -> dict[str, float]:
    """Metrik di test set (USD): MAE, RMSE, R², plus MAPE supaya mudah dijelaskan ("rata-rata meleset x%")."""
    pred = model.predict(X)
    return {
        "mae": float(mean_absolute_error(y, pred)),
        "rmse": float(root_mean_squared_error(y, pred)),
        "r2": float(r2_score(y, pred)),
        "mape": float(np.mean(np.abs((np.asarray(y) - pred) / np.asarray(y)))),
    }


def baseline_metrics(y_train, y_test) -> dict[str, float]:
    """Model paling bodoh: selalu tebak median harga training. Gate harus jauh di atas ini."""
    guess = float(np.median(y_train))
    pred = np.full(len(y_test), guess)
    return {
        "baseline_mae": float(mean_absolute_error(y_test, pred)),
        "baseline_rmse": float(root_mean_squared_error(y_test, pred)),
    }


def quality_gate(metrics: dict[str, float], max_mae: float, min_r2: float) -> None:
    """Gerbang mutu: gagal = raise (BUKAN print), supaya pipeline benar-benar berhenti."""
    reasons = []
    if metrics["mae"] > max_mae:
        reasons.append(f"MAE {format_usd(metrics['mae'])} > batas {format_usd(max_mae)}")
    if metrics["r2"] < min_r2:
        reasons.append(f"R2 {metrics['r2']:.3f} < batas {min_r2:.2f}")
    if reasons:
        raise QualityGateError("; ".join(reasons))


def format_usd(x: float | None) -> str:
    """18234.5 -> '$18,235'"""
    return "-" if x is None else f"${x:,.0f}"
