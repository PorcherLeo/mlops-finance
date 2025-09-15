#!/usr/bin/env python3
"""
S3b – Régression Ridge (avec StandardScaler) pour prédire le rendement J+1.
Usage:
  python src/train_ridge.py --features data/features/features_XXXX.parquet --target_ticker SPY --outdir artifacts --mlflow
"""
import argparse, os, json, numpy as np, pandas as pd
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score, mean_squared_error, mean_absolute_error
from joblib import dump

def load_features(path: str) -> pd.DataFrame:
    try:  return pd.read_parquet(path, engine="pyarrow")
    except Exception: return pd.read_parquet(path, engine="fastparquet")

def build_xy(feats: pd.DataFrame, target_ticker: str):
    X = feats.copy()
    tgt = f"ret_{target_ticker}"
    if tgt not in X.columns:
        raise ValueError(f"{tgt} absent dans les features.")
    # Cible = rendement J+1
    y = X[tgt].shift(-1)
    # Respect causalité: supprime ret_* contemporains (on garde lag*, rsi, macd, sma, vol, price_)
    X = X.drop(columns=[c for c in X.columns if c.startswith("ret_")], errors="ignore")
    data = pd.concat([X, y.rename("y")], axis=1).dropna()
    return data.drop(columns=["y"]), data["y"].astype(float)

def temporal_split(X, y, test_ratio=0.2):
    n = len(X); n_tr = int((1 - test_ratio) * n)
    return X.iloc[:n_tr], X.iloc[n_tr:], y.iloc[:n_tr], y.iloc[n_tr:]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", required=True)
    ap.add_argument("--target_ticker", default="SPY")
    ap.add_argument("--outdir", default="artifacts")
    ap.add_argument("--alpha", type=float, default=1.0)
    ap.add_argument("--mlflow", action="store_true")
    args = ap.parse_args()

    os.makedirs(args.outdir, exist_ok=True)
    feats = load_features(args.features)
    X, y = build_xy(feats, args.target_ticker)
    X_train, X_test, y_train, y_test = temporal_split(X, y)

    pipe = Pipeline([
        ("scaler", StandardScaler(with_mean=True, with_std=True)),
        ("model", Ridge(alpha=args.alpha, random_state=None))
    ])
    pipe.fit(X_train, y_train)

    pred_train = pipe.predict(X_train)
    pred_test  = pipe.predict(X_test)

    metrics = {
        "r2_train": float(r2_score(y_train, pred_train)),
        "r2_test": float(r2_score(y_test, pred_test)),
        "rmse_test": float(mean_squared_error(y_test, pred_test) ** 0.5),
        "mae_test": float(mean_absolute_error(y_test, pred_test)),
        "n_train": int(len(X_train)),
        "n_test": int(len(X_test)),
        "alpha": float(args.alpha),
    }

    model_path = os.path.join(args.outdir, f"ridge_{args.target_ticker}.joblib")
    dump(pipe, model_path)

    pred_csv = os.path.join(args.outdir, f"pred_test_ridge_{args.target_ticker}.csv")
    pd.DataFrame({"date": X_test.index, "y_true": y_test.values, "y_pred": pred_test}).to_csv(pred_csv, index=False)

    with open(os.path.join(args.outdir, f"metrics_ridge_{args.target_ticker}.json"), "w") as f:
        json.dump(metrics, f, indent=2)

    print("[Ridge] Metrics:", metrics)
    print("[Ridge] Modèle →", model_path)
    print("[Ridge] Pred CSV →", pred_csv)

    if args.mlflow:
        try:
            import mlflow
            mlflow.set_experiment("mlops-finance-ridge")
            with mlflow.start_run(run_name=f"ridge_{args.target_ticker}"):
                mlflow.log_params({"model":"Ridge","alpha":args.alpha,"target_ticker":args.target_ticker,"n_features":X.shape[1]})
                for k,v in metrics.items():
                    if isinstance(v,(int,float)): mlflow.log_metric(k,float(v))
                mlflow.log_artifact(model_path)
                mlflow.log_artifact(pred_csv)
                print("[Ridge] MLflow: run enregistré")
        except Exception as e:
            print(f"[Ridge] MLflow logging: {e}")

if __name__ == "__main__":
    main()
