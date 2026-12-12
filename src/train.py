"""src/train.py — pipeline: data -> validasi -> preprocessing -> train -> evaluasi -> QUALITY GATE -> registry.

Jalankan dari folder proyek (server MLflow hidup):
    python -m src.train                                         # pakai config.yaml
    python -m src.train --n-estimators 800 --learning-rate 0.03 # eksperimen lain
    python -m src.train --n-estimators 10 --max-depth 1         # contoh model yang DITOLAK gate
Lewat Docker (kalau Python di laptop bermasalah):
    docker compose run --rm trainer python -m src.train
"""
from __future__ import annotations

import argparse
import logging
import os
import subprocess
import sys
import time
import warnings

import mlflow
import mlflow.sklearn
import numpy as np
import skops.io as sio
from mlflow.models import infer_signature
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from src.config import CATEGORICAL_FEATURES, NUMERIC_FEATURES, ROOT, load_config
from src.data import DataValidationError, file_hash, load_data, remove_outliers, split, validate
from src.evaluate import QualityGateError, baseline_metrics, evaluate, format_usd, quality_gate
from src.logging_utils import setup_logging
from src.registry import alias_version, get_client

warnings.filterwarnings("ignore", message="Hint: Inferred schema contains integer")
log = logging.getLogger("pipeline.train")


def build_pipeline(params: dict, random_state: int) -> TransformedTargetRegressor:
    """Preprocessing + model dalam SATU objek -> disimpan sebagai SATU artifact (anti training-serving skew).

    numerik  : isi nilai kosong dengan median training
    kategori : isi nilai kosong dengan modus, lalu one-hot (kategori baru di produksi -> diabaikan)
    target   : dilatih di log1p(SalePrice), prediksi dikembalikan ke USD dengan expm1
    """
    prep = ColumnTransformer([
        ("num", SimpleImputer(strategy="median"), NUMERIC_FEATURES),
        ("cat", Pipeline([
            ("impute", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore")),
        ]), CATEGORICAL_FEATURES),
    ])
    model = GradientBoostingRegressor(random_state=random_state, **params)
    pipe = Pipeline([("preprocess", prep), ("model", model)])
    return TransformedTargetRegressor(regressor=pipe, func=np.log1p, inverse_func=np.expm1)


def git_sha() -> str:
    if os.getenv("GIT_SHA"):  # di container tidak ada git -> dikirim dari laptop lewat env
        return os.environ["GIT_SHA"]
    try:
        out = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5, cwd=ROOT
        )
        return out.stdout.strip() or "unknown"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description="Latih model harga rumah (Ames) + catat ke MLflow")
    ap.add_argument("--n-estimators", type=int)
    ap.add_argument("--learning-rate", type=float)
    ap.add_argument("--max-depth", type=int)
    ap.add_argument("--subsample", type=float)
    ap.add_argument("--max-mae", type=float, help="override batas quality gate (USD)")
    ap.add_argument("--min-r2", type=float, help="override batas quality gate R²")
    ap.add_argument("--run-name", help="nama run di MLflow (default: dibuat dari parameter)")
    return ap.parse_args(argv)


def main(argv=None) -> int:
    setup_logging(console=os.getenv("LOG_FORMAT", "text"),
                  log_file=os.getenv("LOG_FILE", ROOT / "logs" / "train.jsonl"))
    args = parse_args(argv)
    cfg = load_config()
    params = dict(cfg.model_params)
    for key in ("n_estimators", "learning_rate", "max_depth", "subsample"):
        if getattr(args, key) is not None:
            params[key] = getattr(args, key)
    max_mae = args.max_mae if args.max_mae is not None else cfg.max_mae
    min_r2 = args.min_r2 if args.min_r2 is not None else cfg.min_r2
    run_name = args.run_name or (
        f"gbr{params['n_estimators']}-lr{params['learning_rate']}-depth{params['max_depth']}"
    )
    log.info("pipeline_started", extra={"fields": {"run_name": run_name, "params": params,
                                                   "max_mae": max_mae, "min_r2": min_r2}})

    # 1-3. ambil + validasi + preprocessing baris (berhenti di sini kalau datanya rusak)
    try:
        raw = validate(load_data(cfg.data_path), cfg.min_rows, cfg.max_null_fraction)
    except (DataValidationError, FileNotFoundError) as err:
        print(f"[DATA GAGAL] {err}")
        return 1
    df = remove_outliers(raw, cfg)
    X_train, X_test, y_train, y_test = split(df, cfg.test_size, cfg.random_state)

    client = get_client(cfg)
    mlflow.set_experiment(cfg.experiment)
    try:
        with mlflow.start_run(run_name=run_name) as run:
            # 4. catat SEMUA yang dibutuhkan untuk mengulang run ini
            mlflow.log_params({**params, "model_type": "GradientBoostingRegressor", "target_transform": "log1p",
                               "random_state": cfg.random_state, "test_size": cfg.test_size,
                               "n_rows": len(df), "n_features": X_train.shape[1]})
            mlflow.set_tags({"git_sha": git_sha(), "data_hash": file_hash(cfg.data_path),
                             "dataset": "kaggle/house-prices-advanced-regression-techniques",
                             "max_mae": max_mae, "min_r2": min_r2})

            # 5. latih
            log.info("training_started", extra={"fields": {"run_id": run.info.run_id,
                                                           "train_rows": len(X_train)}})
            t0 = time.perf_counter()
            model = build_pipeline(params, cfg.random_state).fit(X_train, y_train)
            train_seconds = round(time.perf_counter() - t0, 2)
            log.info("training_finished", extra={"fields": {"run_id": run.info.run_id,
                                                            "duration_s": train_seconds}})

            # 6. ukur di test set yang SAMA untuk setiap run (+ baseline sebagai pembanding)
            metrics = {**evaluate(model, X_test, y_test), **baseline_metrics(y_train, y_test),
                       "train_seconds": train_seconds}
            mlflow.log_metrics(metrics)
            log.info("evaluation", extra={"fields": {k: round(v, 4) for k, v in metrics.items()}})
            print(f"\nRun '{run_name}': MAE {format_usd(metrics['mae'])} | RMSE {format_usd(metrics['rmse'])} | "
                  f"R2 {metrics['r2']:.3f} | MAPE {metrics['mape']:.1%}  "
                  f"(baseline median: MAE {format_usd(metrics['baseline_mae'])})")

            # 7. QUALITY GATE: gagal -> exception -> run FAILED, registry tidak pernah melihatnya
            quality_gate(metrics, max_mae, min_r2)
            mlflow.set_tag("quality_gate", "passed")
            log.info("quality_gate_passed", extra={"fields": {"mae": round(metrics["mae"]),
                                                              "r2": round(metrics["r2"], 4)}})

            # 8. lolos gate -> simpan model (format skops, bukan pickle) + daftarkan versi baru
            #    Tipe yang perlu "dipercaya" saat load dihitung dari objek yang KITA buat sendiri.
            trusted = sio.get_untrusted_types(data=sio.dumps(model))
            info = mlflow.sklearn.log_model(
                model,
                name="model",
                registered_model_name=cfg.model_name,
                input_example=X_train.head(3),
                signature=infer_signature(X_train, model.predict(X_train.head(50))),
                serialization_format="skops",
                skops_trusted_types=trusted,
            )
    except QualityGateError as err:
        client.set_tag(run.info.run_id, "quality_gate", "failed")
        log.warning("quality_gate_failed", extra={"fields": {"run_id": run.info.run_id, "reason": str(err)}})
        print(f"[GATE GAGAL] {err}")
        print("             Model TIDAK didaftarkan. Run tetap tercatat di MLflow (status FAILED).")
        return 1

    # 9. versi baru = @challenger. Kalau belum ada champion sama sekali, langsung jadi @champion.
    version = str(info.registered_model_version)
    client.set_registered_model_alias(cfg.model_name, "challenger", version)
    log.info("model_registered", extra={"fields": {"model_name": cfg.model_name, "version": version,
                                                   "alias": "challenger"}})
    print(f"[GATE LOLOS] MAE <= {format_usd(max_mae)} dan R2 >= {min_r2} -> terdaftar sebagai "
          f"{cfg.model_name} v{version} (@challenger)")
    if alias_version(client, cfg.model_name, "champion") is None:
        client.set_registered_model_alias(cfg.model_name, "champion", version)
        log.info("model_promoted", extra={"fields": {"version": version, "reason": "champion pertama"}})
        print(f"             Belum ada champion -> v{version} langsung jadi @champion")
    else:
        print("             Bandingkan & promosikan dengan: python scripts/promote.py")
    return 0


if __name__ == "__main__":
    sys.exit(main())
