"""scripts/traffic.py — kirim trafik "produksi" ke API supaya dashboard Grafana hidup.

    python scripts/traffic.py --scenario live  --n 300            # rumah mirip data training
    python scripts/traffic.py --scenario drift --n 600 --rate 5   # rumah baru/besar (~2 menit)
    python scripts/traffic.py --scenario live --invalid 0.05      # + 5% request rusak (-> 422)

Sengaja hanya memakai modul standar + requests (tanpa pandas) supaya bisa jalan di laptop mana pun.
File data dibuat oleh: python scripts/make_live_data.py
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import sys
import time
from collections import Counter
from pathlib import Path

import requests

ROOT = Path(__file__).resolve().parents[1]
FILES = {"live": ROOT / "data" / "live_normal.csv", "drift": ROOT / "data" / "live_drift.csv"}
NUMERIC = ["OverallQual", "OverallCond", "GrLivArea", "TotalBsmtSF", "LotArea", "GarageCars", "FullBath",
           "BedroomAbvGr", "TotRmsAbvGrd", "Fireplaces", "YearBuilt", "YearRemodAdd"]
CATEGORICAL = ["Neighborhood", "KitchenQual", "ExterQual", "CentralAir", "BldgType"]


def read_rows(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as f:
        return [{**{c: int(float(r[c])) for c in NUMERIC}, **{c: r[c] for c in CATEGORICAL}}
                for r in csv.DictReader(f)]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenario", choices=["live", "drift"], default="live")
    ap.add_argument("--n", type=int, default=300, help="jumlah request")
    ap.add_argument("--rate", type=float, default=20, help="request per detik")
    ap.add_argument("--invalid", type=float, default=0.0, help="proporsi request rusak (0-1)")
    ap.add_argument("--url", default=os.getenv("API_URL", "http://localhost:8000"))
    args = ap.parse_args()

    path = FILES[args.scenario]
    if not path.exists():
        print(f"[GAGAL] {path} tidak ada. Buat dulu: python scripts/make_live_data.py")
        return 1
    rows = read_rows(path)
    rng = random.Random(47)
    session = requests.Session()
    status, versions, latencies = Counter(), Counter(), []

    print(f"Mengirim {args.n} request ({args.scenario}, {len(rows)} rumah unik) ke {args.url}/predict ...")
    for i in range(1, args.n + 1):
        payload = dict(rng.choice(rows))
        if rng.random() < args.invalid:
            payload["Neighborhood"] = "Jakarta"  # sengaja salah -> 422
        t0 = time.perf_counter()
        try:
            r = session.post(f"{args.url}/predict", json=payload, timeout=10)
            status[r.status_code] += 1
            if r.status_code == 200:
                versions[r.json()["model_version"]] += 1
        except requests.RequestException:
            status["koneksi gagal"] += 1
        latencies.append((time.perf_counter() - t0) * 1000)
        if i % 100 == 0:
            print(f"  {i}/{args.n} terkirim")
        time.sleep(max(0.0, 1 / args.rate - (time.perf_counter() - t0)))

    latencies.sort()
    p95 = latencies[int(0.95 * (len(latencies) - 1))]
    print(f"Selesai. status={dict(status)} versi_model={dict(versions)} p95_client={p95:.1f} ms")
    return 0 if status.get(200, 0) > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
