"""src/config.py — baca config.yaml, lalu izinkan override dari environment variable.

Kenapa begini? Supaya angka (path, threshold, alamat server) tidak di-hardcode di kode,
dan laptop / container / CI bisa memakai nilai berbeda tanpa mengubah satu baris kode pun.
Daftar fitur juga didefinisikan di sini: SATU sumber kebenaran untuk training, API, dan drift report.
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]  # folder proyek (tempat config.yaml)

# Fitur dipilih dari 79 kolom Kaggle: korelasi kuat dengan SalePrice, nilai kosong sedikit,
# dan bisa diisi wajar oleh pengguna API (bukan kolom teknis yang jarang diketahui).
NUMERIC_FEATURES = [
    "OverallQual",    # kualitas material & finishing (1-10)
    "OverallCond",    # kondisi umum rumah (1-10)
    "GrLivArea",      # luas bangunan di atas tanah (sq ft)
    "TotalBsmtSF",    # luas basement (sq ft)
    "LotArea",        # luas tanah (sq ft)
    "GarageCars",     # kapasitas garasi (mobil)
    "FullBath",       # kamar mandi lengkap di atas tanah
    "BedroomAbvGr",   # kamar tidur di atas tanah
    "TotRmsAbvGrd",   # total ruangan di atas tanah (tanpa kamar mandi)
    "Fireplaces",     # jumlah perapian
    "YearBuilt",      # tahun dibangun
    "YearRemodAdd",   # tahun renovasi (= YearBuilt kalau tidak pernah)
]
CATEGORICAL_FEATURES = [
    "Neighborhood",   # lingkungan di kota Ames
    "KitchenQual",    # kualitas dapur
    "ExterQual",      # kualitas eksterior
    "CentralAir",     # AC sentral (Y/N)
    "BldgType",       # tipe bangunan
]
FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES
TARGET = "SalePrice"

# Kategori yang dikenal (dari data_description.txt + train.csv). Dipakai validasi data & schema API.
CATEGORIES: dict[str, list[str]] = {
    "Neighborhood": [
        "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr", "CollgCr", "Crawfor", "Edwards",
        "Gilbert", "IDOTRR", "MeadowV", "Mitchel", "NAmes", "NoRidge", "NPkVill", "NridgHt",
        "NWAmes", "OldTown", "SWISU", "Sawyer", "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
    ],
    "KitchenQual": ["Ex", "Gd", "TA", "Fa", "Po"],
    "ExterQual": ["Ex", "Gd", "TA", "Fa", "Po"],
    "CentralAir": ["Y", "N"],
    "BldgType": ["1Fam", "2fmCon", "Duplex", "TwnhsE", "Twnhs"],
}


@dataclass(frozen=True)
class Config:
    model_name: str
    experiment: str
    data_path: Path
    test_size: float
    min_rows: int
    max_null_fraction: float
    outlier_min_grlivarea: float
    outlier_max_price: float
    model_params: dict
    random_state: int
    max_mae: float
    min_r2: float
    tracking_uri: str


def load_config(path: str | Path | None = None) -> Config:
    path = Path(path or os.getenv("CONFIG_PATH", ROOT / "config.yaml"))
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    model = dict(raw["model"])
    random_state = int(model.pop("random_state"))
    data = raw["data"]
    gate = raw["quality_gate"]
    return Config(
        model_name=raw["project"]["model_name"],
        experiment=raw["project"]["experiment"],
        data_path=ROOT / data["path"],
        test_size=float(data["test_size"]),
        min_rows=int(data["min_rows"]),
        max_null_fraction=float(data["max_null_fraction"]),
        outlier_min_grlivarea=float(data["outlier_min_grlivarea"]),
        outlier_max_price=float(data["outlier_max_price"]),
        model_params=model,
        random_state=random_state,
        # environment variable menang atas config.yaml
        max_mae=float(os.getenv("MAX_MAE", gate["max_mae"])),
        min_r2=float(os.getenv("MIN_R2", gate["min_r2"])),
        tracking_uri=os.getenv("MLFLOW_TRACKING_URI", raw["mlflow"]["tracking_uri"]),
    )
