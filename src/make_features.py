#!/usr/bin/env python3
"""
S2 – Feature engineering à partir des prix ingérés
Usage:
  python src/make_features.py --rawdir data/raw --outdir data/features --roll 20
"""
import argparse
import os
import glob
import pandas as pd
import numpy as np


def latest_file(folder: str, pattern: str = "prices_*.parquet") -> str:
    files = sorted(glob.glob(os.path.join(folder, pattern)))
    if not files:
        raise FileNotFoundError(f"Aucun fichier trouvé dans {folder} avec {pattern}")
    return files[-1]


def make_features_from_parquet(raw_path: str, roll: int = 20) -> pd.DataFrame:
    # Lecture parquet avec fallback de moteur pour éviter les soucis de versions
    try:
        df = pd.read_parquet(raw_path, engine="pyarrow")
    except Exception:
        df = pd.read_parquet(raw_path, engine="fastparquet")

    # On garde uniquement Adj Close
    px = df[df["field"].eq("Adj Close")].copy()

    # Pivot -> index=date, colonnes=ticker
    wide = (
        px.pivot(index="date", columns="ticker", values="value")
          .sort_index()
          .ffill()
          .dropna(how="all")
    )

    # Features de base
    rets = wide.pct_change().rename(columns=lambda c: f"ret_{c}")
    vol = rets.rolling(roll).std().rename(columns=lambda c: c.replace("ret_", f"vol{roll}_"))
    sma20 = wide.rolling(20).mean().rename(columns=lambda c: f"sma20_{c}")
    sma50 = wide.rolling(50).mean().rename(columns=lambda c: f"sma50_{c}")

    feats = pd.concat([wide.add_prefix("price_"), rets, vol, sma20, sma50], axis=1)

    # --- Lags de rendements (1..5 jours) ---
    lags = []
    for L in [1, 2, 3, 5]:
        l = rets.shift(L).add_prefix(f"lag{L}_")
        lags.append(l)

    # --- Indicateurs techniques simples (RSI 14, MACD 12-26-9) ---
    def rsi(series: pd.Series, n: int = 14) -> pd.Series:
        delta = series.diff()
        up = delta.clip(lower=0).rolling(n, min_periods=n).mean()
        down = -delta.clip(upper=0).rolling(n, min_periods=n).mean()
        rs = up / (down.replace(0, np.nan))
        return 100 - (100 / (1 + rs))

    # RSI se calcule sur les prix (wide), colonne par colonne
    rsi14 = wide.apply(rsi, n=14).rename(columns=lambda c: f"rsi14_{c}")

    # MACD 12-26 et signal 9
    ema12 = wide.ewm(span=12, adjust=False).mean()
    ema26 = wide.ewm(span=26, adjust=False).mean()
    macd = (ema12 - ema26).rename(columns=lambda c: f"macd_{c}")
    # signal = EMA 9 du MACD, colonne par colonne
    signal = macd.apply(lambda s: s.ewm(span=9, adjust=False).mean()).rename(columns=lambda c: f"macdSig_{c}")

    # Concat final (base + lags + indicateurs)
    feats = pd.concat([feats] + lags + [rsi14, macd, signal], axis=1)

    # Nettoyage index/NaN
    feats.index = pd.to_datetime(feats.index)
    # Retire les premières lignes peu renseignées (fenêtre max ~50)
    feats = feats.iloc[50:]

    # Sanitize des dtypes (évite soucis d’extensions pyarrow)
    feats = feats.copy()
    period_cols = [c for c, dt in feats.dtypes.items() if str(dt).startswith("period")]
    for c in period_cols:
        feats[c] = feats[c].astype(str)
    for c in feats.columns:
        if np.issubdtype(feats[c].dtype, np.number):
            feats[c] = pd.to_numeric(feats[c], errors="coerce")
        else:
            feats[c] = feats[c].astype("object")

    return feats


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rawdir", type=str, default="data/raw", help="Dossier des fichiers bruts parquet")
    ap.add_argument("--outdir", type=str, default="data/features", help="Dossier de sortie")
    ap.add_argument("--roll", type=int, default=20, help="Fenêtre pour la volatilité (jours)")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    raw_path = latest_file(args.rawdir, "prices_*.parquet")
    feats = make_features_from_parquet(raw_path, roll=args.roll)

    ts = os.path.basename(raw_path).replace("prices_", "").replace(".parquet", "")
    out_path = os.path.join(args.outdir, f"features_{ts}.parquet")

    # Écriture parquet avec fallback de moteur
    try:
        feats.to_parquet(out_path, index=True, engine="pyarrow")
    except Exception:
        feats.to_parquet(out_path, index=True, engine="fastparquet")

    print(f"[S2] Features sauvegardées → {out_path}")
    print("[S2] Colonnes exemples:", list(feats.columns)[:10])


if __name__ == "__main__":
    main()
