#!/usr/bin/env python3
"""
S3b – Baseline ARIMA (prédiction du rendement J+1 pour un ticker).
Usage:
  python src/train_arima.py --features data/features/features_XXXX.parquet --target_ticker SPY --outdir artifacts --mlflow
Sorties:
  - artifacts/pred_test_arima_<TICKER>.csv (date, y_pred)
  - artifacts/metrics_arima_<TICKER>.json
"""
import argparse, os, json, numpy as np, pandas as pd
from statsmodels.tsa.arima.model import ARIMA

def load_features(path: str) -> pd.DataFrame:
    try:  return pd.read_parquet(path, engine="pyarrow")
    except Exception: return pd.read_parquet(path, engine="fastparquet")

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--target_ticker", default="SPY")
    ap.add_argument("--outdir", default="artifacts")
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args()
    os.makedirs(args.outdir, exist_ok=True)

    feats = load_features(args.features).sort_index()
    tgt = f"ret_{args.target_ticker}"
    if tgt not in feats.columns:
        raise ValueError(f"Colonne absente: {tgt}")

    # Série de rendements
    y = feats[tgt].dropna().astype(float)

    # Split train/test simple (80/20 temporel)
    n = len(y)
    n_tr = int(n * 0.8)
    y_tr, y_te = y.iloc[:n_tr], y.iloc[n_tr:]

    # ARIMA simple; fallback si non inversible
    order_candidates = [(1,0,0), (1,1,0), (2,0,0)]
    model = None
    for order in order_candidates:
        try:
            model = ARIMA(y_tr, order=order).fit(method_kwargs={"warn_convergence": False})
            best_order = order
            break
        except Exception:
            continue
    if model is None:
        # dernier recours
        model = ARIMA(y_tr, order=(1,0,0)).fit(method_kwargs={"warn_convergence": False})
        best_order = (1,0,0)

    # Forecast taille test (one-shot)
    fc = model.forecast(steps=len(y_te))
    preds = pd.Series(fc.values, index=y_te.index, name="y_pred")

    # Metrics (retours continus)
    rmse = float(np.sqrt(np.mean((y_te.values - preds.values)**2)))
    mae  = float(np.mean(np.abs(y_te.values - preds.values)))

    # Save predictions
    pred_csv = os.path.join(args.outdir, f"pred_test_arima_{args.target_ticker}.csv")
    pd.DataFrame({"date": preds.index, "y_pred": preds.values}).to_csv(pred_csv, index=False)

    # Save metrics
    metrics = {
        "rmse_test": rmse,
        "mae_test": mae,
        "n_train": int(len(y_tr)),
        "n_test": int(len(y_te)),
        "order": best_order,
    }
    with open(os.path.join(args.outdir, f"metrics_arima_{args.target_ticker}.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("[ARIMA] Metrics:", metrics)
    print("[ARIMA] Pred CSV →", pred_csv)

    if args.mlflow:
        try:
            import mlflow
            mlflow.set_experiment("mlops-finance-arima")
            with mlflow.start_run(run_name=f"arima_{args.target_ticker}"):
                mlflow.log_param("order", best_order)
                mlflow.log_metric("rmse_test", rmse)
                mlflow.log_metric("mae_test", mae)
                mlflow.log_artifact(pred_csv)
        except Exception as e:
            print("[ARIMA] MLflow:", e)

if __name__ == "__main__":
    main()
