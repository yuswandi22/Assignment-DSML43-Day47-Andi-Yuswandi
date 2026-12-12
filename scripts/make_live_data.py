"""scripts/make_live_data.py — buat dua file data "produksi" dari test.csv Kaggle (rumah yang TIDAK
dipakai training) untuk simulasi trafik dan laporan drift.

    python scripts/make_live_data.py
      -> data/live_normal.csv : sampel acak test.csv           (distribusi sama dengan training)
      -> data/live_drift.csv  : hanya rumah dibangun >= 2000   (segmen bergeser)

Kenapa drift dibuat dengan FILTER SEGMEN, bukan angka acak? Ini meniru kejadian nyata: misalnya
API mulai dipakai oleh developer perumahan baru, jadi yang datang hampir semua rumah baru, lebih besar,
kualitas lebih tinggi, dan di lingkungan tertentu (NridgHt, Somerst, ...). Model tidak salah, tapi
populasi inputnya tidak lagi sama dengan data training.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # supaya bisa import src.*

from src.config import CATEGORICAL_FEATURES, CATEGORIES, FEATURES, ROOT  # noqa: E402


def usable(df: pd.DataFrame) -> pd.DataFrame:
    """Hanya baris yang lengkap & lolos schema API (nilai kosong / kategori asing dibuang)."""
    df = df.dropna(subset=FEATURES)
    for col in CATEGORICAL_FEATURES:
        df = df[df[col].isin(CATEGORIES[col])]
    df = df[df["YearRemodAdd"] >= df["YearBuilt"]]
    return df


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--source", default=str(ROOT / "data" / "test.csv"))
    ap.add_argument("--n", type=int, default=400, help="jumlah baris live_normal")
    ap.add_argument("--drift-min-year", type=int, default=2000)
    ap.add_argument("--seed", type=int, default=47)
    args = ap.parse_args()

    src = pd.read_csv(args.source)
    pool = usable(src)
    normal = pool.sample(n=min(args.n, len(pool)), random_state=args.seed)
    drift = pool[pool["YearBuilt"] >= args.drift_min_year]

    out_dir = ROOT / "data"
    keep = ["Id"] + FEATURES
    normal[keep].to_csv(out_dir / "live_normal.csv", index=False)
    drift[keep].to_csv(out_dir / "live_drift.csv", index=False)
    print(f"Sumber {args.source}: {len(src)} baris, {len(pool)} lengkap & valid")
    print(f"  data/live_normal.csv : {len(normal)} baris (sampel acak)")
    print(f"  data/live_drift.csv  : {len(drift)} baris (YearBuilt >= {args.drift_min_year})")
    cols = ["GrLivArea", "OverallQual", "YearBuilt", "GarageCars"]
    print("\nRata-rata fitur:\n" + pd.DataFrame({
        "normal": normal[cols].mean(), "drift": drift[cols].mean()}).round(1).to_string())
    return 0


if __name__ == "__main__":
    sys.exit(main())
