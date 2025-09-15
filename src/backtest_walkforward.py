#!/usr/bin/env python3
"""
Walk-forward backtest: fenêtres glissantes Train/Test + réentraînement.
Usage:
  python src/backtest_walkforward.py --features data/features/features_XXXX.parquet \
    --target_ticker SPY --model ridge --n_splits 6 --train_years 3 --test_months 6 --outdir artifacts
"""
import argparse, os, json, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge

def load_features(path: str) -> pd.DataFrame:
    try:  return pd.read_parquet(path, engine="pyarrow")
    except Exception: return pd.read_parquet(path, engine="fastparquet")

def prepare_xy(feats: pd.DataFrame, target_ticker: str):
    X = feats.copy().sort_index()
    tgt = f"ret_{target_ticker}"
    if tgt not in X.columns:
        raise ValueError(f"{tgt} absent.")
    y_next = X[tgt].shift(-1)  # cible J+1
    # retire ret_* contemporains des features
    X = X.drop(columns=[c for c in X.columns if c.startswith("ret_")], errors="ignore")
    df = pd.concat([X, y_next.rename("y")], axis=1).dropna()
    return df.drop(columns=["y"]), df["y"].astype(float)

def sharpe(returns: pd.Series, rf=0.0):
    returns = pd.Series(returns).dropna()
    if returns.empty: return np.nan
    mu = returns.mean() - rf/252.0
    sd = returns.std()
    return np.sqrt(252) * (mu / sd) if (sd and np.isfinite(sd)) else np.nan

def max_dd(cum: pd.Series):
    cum = pd.Series(cum).dropna()
    if cum.empty: return np.nan
    peak = cum.cummax()
    dd = (cum / peak) - 1.0
    return float(dd.min())

def run_split(X: pd.DataFrame, y: pd.Series, start_train, end_train, end_test):
    X_tr = X.loc[(X.index >= start_train) & (X.index <= end_train)]
    X_te = X.loc[(X.index > end_train) & (X.index <= end_test)]
    if len(X_te) < 10 or len(X_tr) < 50:
        return None
    y_tr = y.loc[X_tr.index]
    y_te = y.loc[X_te.index]

    pipe = Pipeline([("scaler", StandardScaler()), ("mdl", Ridge(alpha=1.0))])
    pipe.fit(X_tr, y_tr)

    pred = pipe.predict(X_te)
    # signaux: investi si prédiction > 0
    signal = (pred > 0).astype(int)

    # Wrap en Series alignées sur les dates de test
    sig_s = pd.Series(signal, index=X_te.index)
    y_true_s = pd.Series(y_te.values.astype(float), index=X_te.index)

    ret_strat = sig_s * y_true_s
    ret_bench = y_true_s

    cum_s = (1.0 + ret_strat).cumprod()
    cum_b = (1.0 + ret_bench).cumprod()

    metrics = {
        "start_train": str(pd.to_datetime(start_train).date()),
        "end_train": str(pd.to_datetime(end_train).date()),
        "start_test": str(pd.to_datetime(X_te.index.min()).date()),
        "end_test": str(pd.to_datetime(end_test).date()),
        "sharpe_strat": float(sharpe(ret_strat)),
        "sharpe_bench": float(sharpe(ret_bench)),
        "mdd_strat": float(max_dd(cum_s)),
        "mdd_bench": float(max_dd(cum_b)),
        "final_cum_strat": float(cum_s.iloc[-1]),
        "final_cum_bench": float(cum_b.iloc[-1]),
        "n_test": int(len(X_te)),
    }
    return metrics

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--target_ticker", default="SPY")
    ap.add_argument("--model", choices=["ridge"], default="ridge")
    ap.add_argument("--train_years", type=int, default=3)
    ap.add_argument("--test_months", type=int, default=6)
    ap.add_argument("--n_splits", type=int, default=6)
    ap.add_argument("--outdir", default="artifacts")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    feats = load_features(args.features)
    X, y = prepare_xy(feats, args.target_ticker)
    idx = pd.to_datetime(X.index).sort_values()

    # Fenêtres glissantes
    splits = []
    start = idx.min().normalize()
    while len(splits) < args.n_splits:
        end_train = start + pd.DateOffset(years=args.train_years) - pd.DateOffset(days=1)
        end_test = end_train + pd.DateOffset(months=args.test_months)
        if end_test > idx.max(): break
        splits.append((start, end_train, end_test))
        start = start + pd.DateOffset(months=args.test_months)  # slide

    all_metrics = []
    for st, etr, ete in splits:
        m = run_split(X, y, st, etr, ete)
        if m: all_metrics.append(m)

    out_json = os.path.join(args.outdir, f"walkforward_{args.target_ticker}.json")
    with open(out_json, "w") as f:
        json.dump({"splits": all_metrics}, f, indent=2)
    print("[WF] Résumé par split:")
    for m in all_metrics:
        print(m)
    print("[WF] JSON →", out_json)

if __name__ == "__main__":
    main()
