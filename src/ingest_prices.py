#!/usr/bin/env python3
"""
S1 – Ingestion des données marchés (yfinance)
Usage:
  python src/ingest_prices.py --config config/tickers.yaml --period 10y --interval 1d --outdir data/raw
"""
import argparse
import datetime as dt
import os
import sys
import time
from typing import List

import numpy as np
import pandas as pd
import yaml

# soft import to give a nicer error if missing
try:
    import yfinance as yf
except Exception:
    print("yfinance n'est pas installé. Fais: pip install -r requirements.txt", file=sys.stderr)
    raise


def load_tickers_from_yaml(path: str) -> List[str]:
    with open(path, "r") as f:
        cfg = yaml.safe_load(f) or {}
    tickers = []
    for _, arr in cfg.items():
        if isinstance(arr, list):
            tickers.extend([str(x).strip() for x in arr if x])
    # unicité / ordre stable
    seen = set()
    out = []
    for t in tickers:
        if t not in seen:
            out.append(t)
            seen.add(t)
    return out


def safe_mkdir(p: str):
    os.makedirs(p, exist_ok=True)


def download_prices(tickers: List[str], period: str, interval: str) -> pd.DataFrame:
    """
    Retourne un DataFrame MultiIndex colonnes (Adj Close, Close, High, Low, Open, Volume)
    indexé par la date.
    """
    if not tickers:
        raise ValueError("Aucun ticker dans la config.")
    # yfinance peut throttle : on réessaie si vide
    for attempt in range(3):
        df = yf.download(
            tickers,
            period=period,
            interval=interval,
            auto_adjust=False,
            group_by="column",
            threads=True,
            progress=False,
        )
        if isinstance(df, pd.DataFrame) and not df.empty:
            return df
        time.sleep(2 * (attempt + 1))
    raise RuntimeError("Échec téléchargement yfinance après 3 tentatives.")


def to_long_format(df: pd.DataFrame) -> pd.DataFrame:
    """
    Convertit le DataFrame large/multi-colonnes de yfinance en format long tidy:
    colonnes = [date, ticker, field, value]
    """
    if isinstance(df.columns, pd.MultiIndex):
        df = df.copy()
        df.columns = ["__".join([str(c) for c in col]).strip() for col in df.columns]
        df_long = df.reset_index().melt(id_vars=["Date"], var_name="col", value_name="value")
        # split 'Adj Close__AAPL' -> field, ticker
        parts = df_long["col"].str.split("__", n=1, expand=True)
        df_long["field"] = parts[0]
        df_long["ticker"] = parts[1]
        df_long = df_long.drop(columns=["col"]).rename(columns={"Date": "date"})
        return df_long[["date", "ticker", "field", "value"]].sort_values(["ticker", "date", "field"])
    else:
        # cas single ticker (pas de MultiIndex)
        df2 = df.reset_index().melt(id_vars=["Date"], var_name="field", value_name="value")
        df2 = df2.rename(columns={"Date": "date"})
        df2["ticker"] = "SINGLE"
        return df2[["date", "ticker", "field", "value"]].sort_values(["date", "field"])


def save_parquet_partitions(df_long: pd.DataFrame, outdir: str, run_ts: str):
    """
    Sauvegarde en deux formats:
      1) Un fichier global (toutes colonnes) pour usage rapide
      2) Un fichier par ticker (partitionné)
    """
    safe_mkdir(outdir)
    # 1) global
    global_path = os.path.join(outdir, f"prices_{run_ts}.parquet")
    df_long.to_parquet(global_path, index=False)
    # 2) par ticker
    for tkr, sub in df_long.groupby("ticker", sort=True):
        p = os.path.join(outdir, f"{tkr}_{run_ts}.parquet")
        sub.to_parquet(p, index=False)
    return global_path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config/tickers.yaml", help="Chemin du fichier YAML des tickers")
    ap.add_argument("--period", type=str, default="10y", help="Fenêtre d'historique (ex: 1y, 5y, 10y, max)")
    ap.add_argument("--interval", type=str, default="1d", help="Intervalle (1d, 1wk, 1mo)")
    ap.add_argument("--outdir", type=str, default="data/raw", help="Répertoire de sortie des fichiers parquet")
    args = ap.parse_args()

    tickers = load_tickers_from_yaml(args.config)
    print(f"[S1] Tickers ({len(tickers)}): {tickers}")

    df = download_prices(tickers, args.period, args.interval)
    df_long = to_long_format(df)

    run_ts = dt.datetime.utcnow().strftime("%Y%m%dT%H%M%SZ")
    path = save_parquet_partitions(df_long, args.outdir, run_ts)
    print(f"[S1] Sauvegarde OK → {path}")
    print("[S1] Exemples d'utilisation:")
    print("  python src/ingest_prices.py --config config/tickers.yaml --period 5y --interval 1d --outdir data/raw")
    print("  python src/ingest_prices.py --config config/tickers.yaml --period 1y --interval 1wk --outdir data/raw")


if __name__ == "__main__":
    main()
