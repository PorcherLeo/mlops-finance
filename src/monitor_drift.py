#!/usr/bin/env python3
import argparse, os, glob, json, numpy as np, pandas as pd
from scipy.stats import ks_2samp

def latest_features(path_glob: str) -> str:
    files = sorted(glob.glob(path_glob))
    if not files: raise FileNotFoundError("Aucun fichier features")
    return files[-1]

def psi(expected: np.ndarray, actual: np.ndarray, bins=10):
    # discretise par quantiles de la dist "expected"
    qs = np.linspace(0,1,bins+1)
    cuts = np.unique(np.quantile(expected[~np.isnan(expected)], qs))
    # éviter 0 divisions
    eps = 1e-6
    E, _ = np.histogram(expected, bins=cuts)
    A, _ = np.histogram(actual,   bins=cuts)
    E = E / max(E.sum(), 1)
    A = A / max(A.sum(), 1)
    return float(np.sum((A - E) * np.log((A + eps) / (E + eps))))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features_glob", default="data/features/features_*.parquet")
    ap.add_argument("--target_ticker", default="SPY")
    ap.add_argument("--lookback_days", type=int, default=90, help="fenêtre récente")
    ap.add_argument("--ref_days", type=int, default=365, help="fenêtre de référence (avant lookback)")
    ap.add_argument("--out", default="artifacts/drift_report.json")
    args = ap.parse_args()

    fpath = latest_features(args.features_glob)
    df = pd.read_parquet(fpath)
    df = df.sort_index()
    df.index = pd.to_datetime(df.index)

    cutoff_recent = df.index.max()
    recent_start = cutoff_recent - pd.Timedelta(days=args.lookback_days)
    ref_end = recent_start - pd.Timedelta(days=1)
    ref_start = ref_end - pd.Timedelta(days=args.ref_days)

    recent = df.loc[(df.index >= recent_start) & (df.index <= cutoff_recent)]
    ref = df.loc[(df.index >= ref_start) & (df.index <= ref_end)]

    cols = [c for c in df.columns if c.startswith(("lag1_","lag2_","lag3_","vol","rsi14_","macd_","macdSig_"))]
    tgt_col = f"ret_{args.target_ticker}"

    res = {"windows":{
        "recent":[str(recent.index.min()), str(recent.index.max())],
        "reference":[str(ref.index.min()), str(ref.index.max())]
    }, "psi":{}, "ks":{}}

    for c in cols[:40]:  # limite pour garder léger
        try:
            res["psi"][c] = psi(ref[c].values.astype(float), recent[c].values.astype(float))
        except Exception:
            pass

    if tgt_col in df.columns:
        try:
            ks = ks_2samp(ref[tgt_col].dropna().values, recent[tgt_col].dropna().values).statistic
            res["ks"][tgt_col] = float(ks)
        except Exception:
            pass

    os.makedirs(os.path.dirname(args.out), exist_ok=True)
    with open(args.out,"w") as f:
        json.dump(res, f, indent=2)
    print("[DRIFT] écrit →", args.out)

if __name__ == "__main__":
    main()
