"""app/schemas.py — kontrak input/output API (Pydantic).

Nama field = nama kolom training (src/config.py FEATURES), jadi request bisa langsung jadi DataFrame.
Validasi di sini = garis pertahanan pertama: input aneh ditolak 422 SEBELUM menyentuh model.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

NeighborhoodType = Literal[
    "Blmngtn", "Blueste", "BrDale", "BrkSide", "ClearCr", "CollgCr", "Crawfor", "Edwards",
    "Gilbert", "IDOTRR", "MeadowV", "Mitchel", "NAmes", "NoRidge", "NPkVill", "NridgHt",
    "NWAmes", "OldTown", "SWISU", "Sawyer", "SawyerW", "Somerst", "StoneBr", "Timber", "Veenker",
]
QualityType = Literal["Ex", "Gd", "TA", "Fa", "Po"]  # Excellent, Good, Typical/Average, Fair, Poor


class HouseFeatures(BaseModel):
    """Satu rumah di Ames, Iowa = satu baris fitur."""

    model_config = ConfigDict(extra="forbid")  # field tak dikenal (typo) -> 422, bukan diam-diam diabaikan

    OverallQual: int = Field(ge=1, le=10, description="Kualitas material & finishing (1-10)", examples=[7])
    OverallCond: int = Field(ge=1, le=10, description="Kondisi umum (1-10)", examples=[5])
    GrLivArea: int = Field(gt=0, le=10_000, description="Luas bangunan di atas tanah (sq ft)", examples=[1710])
    TotalBsmtSF: int = Field(ge=0, le=10_000, description="Luas basement (sq ft)", examples=[856])
    LotArea: int = Field(gt=0, le=250_000, description="Luas tanah (sq ft)", examples=[8450])
    GarageCars: int = Field(ge=0, le=5, description="Kapasitas garasi (mobil)", examples=[2])
    FullBath: int = Field(ge=0, le=5, description="Kamar mandi lengkap", examples=[2])
    BedroomAbvGr: int = Field(ge=0, le=10, description="Kamar tidur", examples=[3])
    TotRmsAbvGrd: int = Field(ge=1, le=20, description="Total ruangan (tanpa kamar mandi)", examples=[8])
    Fireplaces: int = Field(ge=0, le=5, description="Jumlah perapian", examples=[0])
    YearBuilt: int = Field(ge=1850, le=2030, description="Tahun dibangun", examples=[2003])
    YearRemodAdd: int = Field(ge=1850, le=2030, description="Tahun renovasi (= YearBuilt kalau belum)",
                              examples=[2003])
    Neighborhood: NeighborhoodType = Field(examples=["CollgCr"])
    KitchenQual: QualityType = Field(examples=["Gd"])
    ExterQual: QualityType = Field(examples=["Gd"])
    CentralAir: Literal["Y", "N"] = Field(examples=["Y"])
    BldgType: Literal["1Fam", "2fmCon", "Duplex", "TwnhsE", "Twnhs"] = Field(examples=["1Fam"])

    @model_validator(mode="after")
    def _years_consistent(self) -> "HouseFeatures":
        if self.YearRemodAdd < self.YearBuilt:
            raise ValueError("YearRemodAdd tidak boleh lebih awal dari YearBuilt")
        return self


class PredictionResponse(BaseModel):
    predicted_price: int = Field(description="Prediksi harga jual (USD)")
    model_version: str = Field(description="Versi model di MLflow Registry yang menjawab")
    request_id: str = Field(description="ID untuk mencari baris log request ini")
    latency_ms: float


class ErrorResponse(BaseModel):
    """Bentuk SEMUA error dari API sama -> client cukup menangani satu format."""

    error: str
    detail: object | None = None
    request_id: str | None = None
